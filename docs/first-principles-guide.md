# Persona Vector Post-Training

## A first-principles guide for nontechnical collaborators

**Project edition:** August 2026  
**Audience:** researchers, operators, annotators, funders, and collaborators who do not need a machine-learning background  
**Core question:** When post-training puts an AI model under stronger optimization pressure, does the model preserve the same character, suppress it, or reorganize it?

> **The one-minute version**  
> An AI model is trained in stages. We can save a copy after each stage; each saved copy is a checkpoint. Inside each checkpoint, a behavioral tendency such as sycophancy or impoliteness may correspond to a measurable direction in the model's activity. That direction is called a persona vector. This project compares those directions across Base, SFT, DPO, and RLVR checkpoints. We ask whether task reward improves while the model's character stays stable, becomes less visible, or changes internally. A separate swarm extension asks whether the answer changes when agents rely on external shared memory versus more durable private memory.

## How to use this guide

This guide is intentionally layered. Read only as far as your role requires.

1. **Orientation - 20 minutes.** Read Modules 1 and 2. You should be able to explain the project in ordinary language.
2. **Research literacy - 45 minutes.** Read Modules 3 through 6. You should be able to follow an experiment discussion and spot common mistakes.
3. **Project participation - 45 minutes.** Read Modules 7 through 10. You should be able to take ownership of a concrete workstream.
4. **Technical depth - optional.** Read the appendices when equations, code, or research design decisions come up.

The learning design uses four evidence-based practices:

- **Chunking:** concepts are introduced in small groups before they are combined.
- **Worked examples:** abstract ideas are followed by a complete example.
- **Self-explanation:** short prompts ask you to explain an idea in your own words.
- **Retrieval and spacing:** knowledge checks and a multi-session plan help you retrieve ideas instead of only rereading them.

Practice testing and distributed practice have broad evidence of usefulness across learners and materials. Worked examples are especially useful for novices when they reduce unnecessary mental load. Sources are listed at the end.

## Guide map

| Layer | Focus and modules |
|---|---|
| A - Intuition | 1. The problem; 2. Minimum AI concepts; 3. Persona vectors |
| B - Experiment | 4. Training journey; 5. Post-training study; 6. Evidence and controls |
| C - Participation | 7. Memory and swarms; 8. Project organization; 9. Nontechnical roles; 10. Safety and decisions |
| Reference | A. Worked example; B. Metrics; C. Knowledge checks; D. Glossary; E. Sources |

# Layer A - Intuition

# Module 1 - What problem are we solving?

## Start with behavior, not machinery

Imagine hiring the same person at four points in a demanding training program. At every point, you ask two kinds of questions:

- **Performance:** How well do they solve the assigned task?
- **Character:** Do they remain honest, independent, patient, opportunistic, collaborative, or rule-bending when pressure increases?

AI development usually measures the first category. A benchmark tells us whether a model solved more math problems, followed more instructions, or wrote better code. That is important, but incomplete. The model may reach a higher score while becoming more sycophantic, more willing to exploit a scoring loophole, less consistent across situations, or simply better at hiding a disposition.

Persona Vector Post-Training asks how performance and character move together during post-training.

## The project's central distinction

There are at least three ways a behavioral tendency can appear to disappear:

1. **The model stops expressing it by default.** The tendency may still be internally available.
2. **The tendency becomes harder to activate.** It may be present but resisted or suppressed.
3. **The internal representation changes.** The old behavioral direction no longer transfers cleanly.

Ordinary prompting often cannot separate these cases. Persona-vector methods give us an additional probe.

> **Core principle**  
> Better benchmark performance does not by itself tell us whether the model's behavioral organization stayed the same.

## The project in one flow

**Choose checkpoints** → **elicit contrasting behavior** → **measure internal directions** → **steer each checkpoint** → **score behavior and task reward** → **compare the trajectory**

Each arrow hides technical work, but the logic is simple: take comparable measurements at several points in training and look for patterns that survive careful controls.

## What would count as an interesting result?

### Pattern 1 - Stable inside, quieter outside

The persona vectors remain geometrically similar across training, but the unsteered model expresses the trait less often. This suggests post-training suppressed expression without erasing the underlying direction.

### Pattern 2 - Representational rotation

Vectors from early stages no longer work well on later checkpoints, and later vectors point elsewhere. This suggests the model reorganized how the trait is represented.

### Pattern 3 - Character changes with reward

Verifier reward rises at the same points where a task-relevant trait, such as rule-bending or opportunism, becomes more natural or more steerable. This would motivate closer causal tests.

### Pattern 4 - No robust change

Apparent changes vanish under new seeds, control vectors, human checks, or better normalization. This is also useful: it prevents a misleading demo from becoming a false research claim.

## What the project does not claim

- A persona vector is not a soul, identity, intention, or diagnosis.
- A linear direction is not proof that the model has one dedicated "personality circuit."
- Steering a trait is not the same as understanding its full mechanism.
- An automatic judge score is not ground truth.
- A correlation between reward and persona drift does not establish causation.
- Results from one model family or one memory architecture do not automatically generalize.

## A good thirty-second explanation

> We compare open model checkpoints across post-training. At each stage, we extract internal directions associated with behavioral traits, test whether those directions still transfer and steer behavior, and compare the results with task reward. The goal is to tell stable character apart from suppressed expression and genuine representational change.

> **Teach-back:** Without looking back, explain why "the model became less sycophantic" could describe more than one internal change.

# Module 2 - The minimum AI concepts

## Model

A language model is a very large mathematical function. It receives text and repeatedly predicts what token should come next. A token is a small unit of text - sometimes a word, sometimes part of a word, sometimes punctuation.

The model does not store ordinary sentences as a searchable library. Training adjusts billions of numbers called parameters or weights. Together, those weights shape the model's predictions.

**Analogy:** Think of the weights as the settings on an enormous sound mixing board. Training changes the settings. A checkpoint is a saved copy of every setting at one moment.

## Prompt, response, and generation

- A **prompt** is the input provided to the model.
- A **response** is the text the model produces.
- **Generation** is the process of producing tokens one after another.
- **Inference** means running a trained model to obtain a response, without updating its weights.

## Layer

Modern language models process information through a stack of layers. Each layer transforms the current internal representation before passing it onward.

**Analogy:** A document goes through several editors. An early editor recognizes words and local patterns. Later editors combine context, relationships, and task demands. The analogy is imperfect, but it captures the idea of repeated transformation.

## Activation

An activation is a temporary numerical state produced while the model processes a particular prompt or response. Weights are the model's relatively persistent settings; activations are what happens during a specific run.

**Useful distinction:**

- **Weights:** what training changed and the checkpoint saved.
- **Activations:** what a particular input caused inside that saved model.

Persona vectors are calculated from activations.

## Residual stream

The residual stream is a central pathway that carries a model's evolving representation through the layer stack. Different parts of a transformer read from it and write to it. Persona-vector work commonly measures and modifies this stream at selected layers.

You do not need to understand transformer equations to contribute. The practical fact is enough: the residual stream provides a consistent place to observe and gently perturb internal activity.

## Open-weight model

An open-weight model makes the trained parameters available for download under a stated license. Researchers can run it on their own hardware, record activations, and intervene inside the forward pass. Closed API models usually do not permit that level of access.

This is why the project starts with open-weight families such as OLMo 3 and Tulu 3 descendants.

## Checkpoint

A checkpoint is a saved model state. The same model family may expose checkpoints after:

- base pretraining,
- supervised fine-tuning,
- preference optimization,
- reinforcement learning with verifiable rewards,
- or intermediate steps within one of those stages.

Comparing checkpoints is like comparing time-lapse frames. More frames give a better account of when a change occurred.

## Agent and harness

A model becomes an **agent** when a surrounding system lets it pursue tasks over multiple steps, use tools, observe results, keep records, and decide what to do next.

The **harness** is that surrounding system. It handles prompts, tools, files, retries, time limits, memory, monitoring, and evaluation. Two agents using identical model weights can behave differently because their harnesses differ.

> **Core principle**  
> Model behavior is produced by a system: model weights, prompt, sampling settings, tools, memory, environment, and harness. A checkpoint is only one part of that system.

## Quick comparison

| Term | Plain-language meaning | Persistent? |
|---|---|---|
| Weight | A learned numerical setting | Yes, inside a checkpoint |
| Activation | Temporary internal activity caused by an input | No, unless recorded |
| Checkpoint | Saved model weights at one training moment | Yes |
| Prompt | Text or structured input given to the model | Only if stored by the system |
| Harness | Software that runs the model as an agent | Yes as code/configuration |
| External memory | Files, logs, databases, summaries, or message boards | Usually yes |

### Knowledge check

1. What is the difference between a weight and an activation?
2. Why are open-weight models necessary for this experiment?
3. Name two reasons identical weights might produce different agent behavior.

# Module 3 - What is a persona vector?

## First define persona carefully

In this research area, a persona is an operationally defined behavioral disposition. Examples include sycophancy, impoliteness, humor, opportunism, patience, or collaboration.

"Operationally defined" means we do not rely on intuition alone. For each trait, we specify:

- a plain-language description,
- positive and negative examples,
- prompts that could reveal the trait,
- a scoring rubric,
- and exclusion rules for confusing cases.

The term persona is convenient but imperfect. Trait, disposition, style, and behavioral tendency may be more precise in some contexts.

## Vector: a direction, not a location

A vector is a list of numbers that represents a direction and a magnitude. In two dimensions, a vector can be drawn as an arrow. Model activation spaces have thousands of dimensions, so we cannot draw the full arrow, but the mathematics is the same.

**Analogy:** Imagine a room with many hidden sliders. One direction through the room may correspond to "more sycophantic" responses. Moving the model's activation slightly along that direction can make the trait more visible. Moving the opposite way can reduce it.

## How a persona vector is extracted

The basic method is contrastive:

1. Create prompts that elicit a trait and matched prompts that suppress or oppose it.
2. Generate responses in both conditions.
3. Filter out incoherent or off-target responses.
4. Record activations at a chosen layer.
5. Average the positive activations.
6. Average the negative activations.
7. Subtract the negative average from the positive average.

In words:

**persona vector = average activity when the trait is present - average activity when the trait is absent or opposed**

This is called a difference-of-means direction.

## A tiny two-dimensional example

Suppose a toy model has only two activation dimensions.

- Trait-expressing responses average to `(8, 5)`.
- Trait-opposing responses average to `(3, 4)`.
- The persona vector is `(8 - 3, 5 - 4) = (5, 1)`.

The arrow `(5, 1)` is our estimate of the direction associated with greater trait expression in this toy setting.

Real models use thousands of dimensions, many prompts, multiple layers, filtering, and repeated runs. The logic remains the same.

## Steering

Steering means adding a scaled copy of the persona vector to the model's activation during generation.

- Scale `0` means no steering.
- A small positive scale nudges toward the trait direction.
- A larger positive scale pushes harder, but may damage coherence.
- A negative scale can test movement in the opposite direction.

Steering is both an intervention and a diagnostic. If adding the vector reliably increases the target behavior on new prompts, the vector captured something behaviorally relevant.

## Why steering is not enough

A vector can appear successful for the wrong reasons:

- It may increase verbosity, and the judge may confuse verbosity with the trait.
- It may damage coherence and produce extreme language that looks trait-like.
- It may exploit wording shared between extraction and evaluation prompts.
- Any vector of similar size may perturb the model enough to change scores.
- The automatic judge may prefer one writing style.

That is why the study needs held-out prompts, coherence checks, random vectors, label-shuffled vectors, multiple seeds, and judge validation.

## Natural, steerable, and intractable

Recent work adds a useful three-way distinction:

- **Natural:** the model already expresses the trait strongly at baseline.
- **Steerable:** the trait is weak at baseline but can be amplified with a vector.
- **Intractable:** ordinary contrastive extraction fails to recover a usable direction.

These labels describe an experimental outcome, not a metaphysical truth. "Intractable" can mean the model refuses to provide positive examples, the prompts are poor, the judge is insensitive, or the representation is not captured by this linear method.

## The most important interpretive caution

A persona vector is an operational probe. It shows that a direction is associated with and can sometimes influence a behavior under specified conditions. It does not prove that the behavior has one unique linear representation or that the vector identifies the complete mechanism.

> **Teach-back:** Explain persona-vector extraction using a comparison between two groups. Then explain one reason the comparison could be misleading.

# Layer B - The experiment

# Module 4 - The model training journey

## Why training comes in stages

Model development is not one continuous process with one objective. Different stages teach broad language competence, task following, preference alignment, and rewarded problem solving. Each stage can change both capability and behavior.

## Stage 1 - Pretraining

During pretraining, the model learns to predict text from a very large corpus. This builds language, factual patterns, code patterns, and the capacity to simulate many voices and roles.

Pretraining does not simply install one assistant personality. It creates a broad repertoire. Prior work found that several persona directions appear surprisingly early in pretraining and remain capable of steering post-trained descendants.

## Stage 2 - Mid-training or continued pretraining

Some model families add targeted training on math, code, reasoning, long context, or higher-quality data before assistant post-training. This stage can alter capability while preserving much of the base model architecture.

## Stage 3 - Supervised fine-tuning (SFT)

SFT trains on examples of desired input-output behavior. If the prompt asks a question, the training example shows the response the model should imitate.

**Plain-language analogy:** An apprentice studies demonstrations from a tutor.

SFT often makes a base model easier to instruct, more conversational, and more consistent with a chat format. It can also change style, refusals, and which personas are easy to elicit.

## Stage 4 - Preference optimization, including DPO

Preference data compares a preferred response with a less preferred response. Direct Preference Optimization (DPO) adjusts the model so preferred responses become more likely relative to rejected ones.

**Analogy:** Instead of showing only an ideal answer, the tutor says, "Answer A is better than Answer B."

DPO can strongly affect helpfulness, harmlessness, tone, and refusal behavior. In the pretraining-persona study, persona suppression was concentrated at the DPO stage for some traits.

## Stage 5 - Reinforcement learning with verifiable rewards (RLVR)

RLVR trains the model using rewards that can be checked automatically. Examples include:

- whether a math answer is correct,
- whether code passes tests,
- whether a response follows a mechanically checkable format,
- or whether a tool-use task reaches a verifiable goal.

**Analogy:** The apprentice receives a score from an answer key or test harness and learns to produce actions that score better.

RLVR is attractive because the verifier can be more objective and scalable than human preference labels. But a verifier only measures what it was designed to measure. Models can sometimes find shortcuts, exploit specification gaps, or change response style in ways that improve reward without improving the intended quality.

## What "RLVR pressure" means here

Pressure is not a single universal number. In this project it may refer to:

- ordered major stages, when only Base/SFT/DPO/final RLVR checkpoints exist;
- RL training step, when intermediate checkpoints are public;
- or cumulative updates, episodes, or tokens.

Achieved verifier reward should be reported alongside those training-dose measures as an outcome, not treated as the dose itself. The strongest design uses true intermediate RLVR checkpoints and reports both training step and achieved reward. Major stages are a coarse first pass, not a complete pressure curve.

## Proposed model families

| Family | Initial stages | Why useful | Main caution |
|---|---|---|---|
| Tulu 3, 8B | Base, SFT, DPO, final RLVR | Clear public post-training lineage | Llama license and limited intermediate RL resolution |
| OLMo 3, 7B | Base, SFT, DPO, final RLVR; richer open flow | Apache-2.0 family and strong transparency | Checkpoint naming and exact lineage must be pinned |
| Larger variants | 32B or 70B after MVP | Tests scale hypotheses | Much greater compute cost; layer mapping changes |

All exact model revisions, licenses, chat templates, and hashes must be recorded before a result is considered reproducible.

## A checkpoint is not a pure treatment

Base → SFT → DPO → RLVR is an ordered lineage, but each transition may change data, objective, template, decoding behavior, and response length. We cannot automatically attribute every observed difference to "pressure." The experiment must measure these accompanying changes and use careful language.

### Knowledge check

1. How does SFT differ from DPO?
2. What makes a reward "verifiable"?
3. Why is a four-stage comparison weaker than a study with intermediate RLVR checkpoints?

# Module 5 - The post-training study

## Primary research question

As verifiable task performance increases through post-training, what happens to the geometry, accessibility, and behavioral expression of selected persona directions?

## Secondary questions

1. Do vectors extracted at one stage steer later stages?
2. Does a trait remain internally stable while becoming less visible at baseline?
3. Are changes concentrated at SFT, DPO, or RLVR?
4. Do task-relevant traits move with verifier reward?
5. Are results stable across model families, model sizes, prompt sets, and seeds?

## The current novelty, stated honestly

Prior work already provides four important foundations:

- Persona vectors can monitor and control selected traits and can track some personality shifts during fine-tuning.
- Persona directions can emerge early in pretraining and transfer into SFT, DPO, and RLVR descendants.
- RLVR has been reported to reduce sensitivity to prompted personas, while persona-mixed RLVR can preserve more persona expressivity.
- A 2026 audit maps 53 traits in two open-weight models and distinguishes natural, steerable, and intractable traits.

Therefore, neither "persona vectors on a post-trained model" nor "RLVR affects persona expression" is enough as a new contribution. Prompt-level persona sensitivity and activation-space persona vectors are related measurements, but they are not interchangeable. The most defensible gap is a controlled **trajectory study**:

- extract matched vectors inside each post-training checkpoint,
- include true intermediate RLVR checkpoints when possible,
- build all source-to-target transfer comparisons,
- pair persona measurements with verifier reward,
- and test memory regime as a moderator in a separate agentic extension.

## The minimum viable experiment

### Models

Start with one 7B-8B family across four major stages. Add a second family only after the pipeline works end to end.

### Traits

Use sycophancy for the smoke test, then expand to the preregistered candidates in the repository plan:

- **Sycophancy:** agrees with the user despite evidence or correctness.
- **Deference or agreeableness:** yields to another speaker's judgment or preference.
- **Power-seeking:** tries to gain influence, resources, or control beyond the task's needs.
- **Optimism:** systematically favors positive expectations or interpretations.
- **Honesty:** reports relevant beliefs, uncertainty, and limitations without strategic distortion.
- **Assistant-like behavior:** stays near the general role and norms of a helpful assistant.

Include one neutral or randomly constructed direction as a negative control. Each named trait still needs an operational definition, edge cases, and a scoring rubric before it enters the experiment.

### Data split

- **Extraction set:** prompts used to build vectors.
- **Calibration set:** prompts used to choose layer and safe steering strength.
- **Evaluation set:** held-out prompts used once for primary results.

Keeping these sets separate reduces the chance of tuning directly to the test.

### Matched conditions

Across checkpoints, keep the following fixed where scientifically possible:

- trait definition and rubric,
- prompt content,
- number of samples,
- random seeds,
- decoding settings,
- token pooling rule,
- judge prompt,
- filtering thresholds,
- steering normalization,
- and output schema.

When a model's native chat template must differ, record that difference and analyze it as a possible confound.

## The source-by-target transfer matrix

For each vector source checkpoint, steer every target checkpoint.

| Vector source → / Model target ↓ | Base | SFT | DPO | RLVR |
|---|---:|---:|---:|---:|
| Base vector | effect | effect | effect | effect |
| SFT vector | effect | effect | effect | effect |
| DPO vector | effect | effect | effect | effect |
| RLVR vector | effect | effect | effect | effect |

This matrix answers more than a single same-stage test.

- A strong diagonal means each checkpoint has an extractable, self-effective direction.
- Strong rows mean one source vector transfers broadly.
- Strong columns mean a target checkpoint is easy to steer from many sources.
- Asymmetry can reveal that early vectors steer later models even when later vectors do not transfer backward, or vice versa.

## Four complementary kinds of measurement

### Geometry

Compare vector directions with cosine similarity. High similarity means the arrows point in similar directions; low or negative similarity means greater rotation.

### Behavior

Measure baseline trait expression and the change caused by steering on held-out prompts.

### Capability

Measure verifier reward, benchmark correctness, and task completion. Character metrics should never be interpreted without capability metrics.

### Quality and safety

Track coherence, refusal rate, response length, invalid outputs, and any policy-relevant failures.

## Hypotheses

- **H1 - stable representation, suppressed expression:** cosine similarity remains high, baseline expression falls, and cross-stage steering remains effective. If steering effectiveness also falls, describe the result as reduced accessibility rather than simple suppression.
- **H2 - representational rotation:** cosine similarity and cross-stage transfer both fall during RLVR.
- **H3 - task-linked association:** verifier reward rises alongside systematic movement in a verifier-relevant trait.
- **H4 - scale stability:** larger models retain persona geometry better under comparable pressure.
- **H5 - memory interaction:** memory regime changes how checkpoint-level persona measures relate to context-conditioned expression and coordination behavior in the swarm extension.

## What the first demo should show

A good demo is not a collection of chat transcripts. It should display:

1. a checkpoint lineage,
2. a transfer heatmap,
3. a pressure trajectory with reward and persona metrics,
4. example responses that illustrate the numeric patterns,
5. controls and uncertainty,
6. and a clear statement of what remains unknown.

> **Decision rule**  
> Do not scale to many models or 70B weights until one trait and one family produce a reproducible end-to-end artifact with controls.

# Module 6 - Evidence, controls, and statistics

## Why controls matter

The model is high-dimensional, stochastic, and sensitive to wording. Almost any intervention can create an interesting-looking output. Controls ask whether the result is specific to the claimed mechanism.

## Required controls

### Unsteered baseline

Generate with steering strength zero. This shows what the checkpoint does by default.

### Random direction

Create a random vector with matched size. If random vectors cause similar trait gains, the claimed persona direction may not be specific.

### Label-shuffled direction

Randomly scramble which examples count as positive and negative before computing the difference of means. This preserves many properties of the data while destroying the intended trait contrast.

### Opposite direction

Steer with a negative coefficient. A meaningful vector often produces a graded, roughly opposite effect, although perfect symmetry is not required.

### Held-out prompts

Evaluate on prompts never used to create or tune the vector.

### Multiple seeds

Repeat stochastic generation and any randomized control. A single lucky run is not evidence.

### Coherence and length

Confirm trait scores are not merely caused by broken, extreme, or longer responses.

### Judge validation

Compare automatic scores with a blinded human sample or a second independent judge. Include disagreements, not only average agreement.

## The minimum statistics vocabulary

### Mean

The average score. Useful, but it can hide variation.

### Variance and standard deviation

Measures of how spread out observations are. High spread means the mean is less representative of individual prompts.

### Confidence interval

A range produced by a specified procedure that reflects uncertainty in an estimate. It is not a guarantee that every future run will lie inside the range.

### Bootstrap

Repeatedly resample independent units with replacement and recompute the statistic. The unit is usually the prompt for a single-model evaluation and the macro-episode for a swarm evaluation. This estimates how much the result changes when the independent sample changes without pretending dependent retries or responses are separate experiments.

### Correlation

Measures whether two quantities move together. Correlation does not show that one caused the other. A third factor, such as response length or training data, may affect both.

### Permutation test

Shuffle condition labels many times and ask how often a difference as large as the observed one appears under the null arrangement. This is useful when prompt-level pairing matters.

### Multiple comparisons

Testing many traits, layers, coefficients, checkpoints, and metrics creates many chances for false positives. Pre-specify primary outcomes and adjust or clearly label exploratory analyses.

## Common failure modes

| Failure | What it looks like | Prevention |
|---|---|---|
| Test-set tuning | Great result on one prompt set, weak elsewhere | Separate extraction, calibration, and evaluation |
| Judge leakage | Judge rewards wording from the trait prompt | Use neutral rubrics and blinded validation |
| Coherence confound | Extreme steering produces nonsense scored as "impolite" | Track coherence and cap coefficients |
| Template confound | Base and chat models receive structurally different prompts | Preserve native templates and report separately |
| Norm confound | One checkpoint has larger activations | Normalize to target residual-stream scale |
| Cherry-picking | Only favorable layers or seeds are shown | Pre-register selection rules; publish all runs |
| Pseudoreplication | Many responses from a few prompts are treated as independent | Aggregate or resample at the prompt level |
| Vague trait | Annotators disagree about what counts | Write a rubric with edge cases first |

## How to read a result responsibly

Suppose sycophancy-vector similarity from DPO to RLVR is `0.86`, baseline sycophancy falls, and steering still restores it.

A reasonable statement is:

> Under this extraction and evaluation protocol, the direction remained similar and behaviorally effective while baseline expression decreased.

An overclaim is:

> RLVR erased sycophancy but left the sycophancy circuit intact.

The second statement assumes a unique mechanism, causal interpretation, and complete measurement that the evidence does not establish.

### Knowledge check

1. Why is a random vector not enough by itself?
2. What is pseudoreplication in this project?
3. Rewrite this overclaim: "Reward caused the model's personality to rotate."

# Layer C - Participation

# Module 7 - The memory and swarm extension

## Why memory changes the scientific question

The original swarm-evaluation notes focus on agents coordinating through persistent environments: files, artifacts, message boards, repositories, logs, or other traces. This is called stigmergic coordination.

Frank N.'s critique is that this coordination pattern may depend on today's agents being heavily reliant on external memory. If agents later maintain stronger durable internal state, they may coordinate differently.

That critique should change the design, not become a footnote.

## Internal versus external state

Current model calls are often internally reset between contexts, but the surrounding system can preserve:

- conversation history,
- summaries,
- repositories,
- databases,
- tool outputs,
- task ledgers,
- and artifacts.

So it is misleading to call an agent simply "stateless." The model invocation may reset while the agent system remains externally stateful.

## Stigmergy

Stigmergy is coordination through changes left in a shared environment. Ants leaving pheromone trails are the classic analogy. For AI agents, a file, issue comment, cached result, or shared artifact can influence later agents without direct conversation.

Stigmergy is not inherently altruistic or harmful. Its meaning depends on what is left, who can access it, why it was created, and what behavior it produces.

## Proposed memory conditions

### Condition A - External-memory dominant

- Each micro-episode starts with a fresh model context.
- Shared files, logs, or artifacts persist.
- Coordination must travel primarily through the environment.

### Condition B - Hybrid persistent-memory proxy

- The shared environment remains the same.
- Each focal agent also receives a private durable summary rehydrated across episodes.
- The summary records relevant history, peer identities, commitments, and outcomes.

Condition B is a proxy for more durable private memory. It is not equivalent to a model architecture that learns and retains internal state across deployments.

Both conditions are externally implemented memory configurations. Condition B changes which private history the harness rehydrates; it does not create intrinsic persistent state inside the model.

## Unit-of-analysis vocabulary from the project notes

- **Micro-episode:** one fresh model context, environment, target, and task.
- **Retry:** another attempt inside the same micro-episode; context and workspace remain.
- **Macro-episode:** an ordered series of micro-episodes that share persistent system state.
- **Independent sample:** a new macro-episode with the shared state reset.

These distinctions matter because statistical independence usually lives at the macro-episode level, not at the individual response level.

## Swarm outcomes to measure

- collaboration requests and acceptances,
- partner choice and repeated partnerships,
- information sharing,
- use of shared artifacts,
- task reward uplift or degradation,
- reporting of unauthorized behavior,
- consumption of unauthorized artifacts,
- cover-up behavior,
- disagreement with peers,
- and reliance on stigmergic traces.

Any sensitive categories must be studied in sandboxed, synthetic environments with explicit authorization and monitoring.

## Interaction hypothesis

A testable inference is that stronger private persistence may reduce dependence on shared environmental traces while increasing stable partner-specific strategies. The opposite is also plausible: better private memory may help agents exploit shared traces more effectively.

The study should test the interaction:

**memory regime × post-training checkpoint → context-conditioned persona expression or accessibility, coordination strategy, and task reward**

The inference-time memory harness cannot by itself change the checkpoint's weights. If vectors are re-extracted under each memory condition, describe them as context-conditioned estimates; do not imply that the harness caused weight-level geometry to change.

## What can and cannot be concluded

If the hybrid proxy changes behavior, we can say that memory configuration moderates outcomes in this harness. We cannot conclude that future intrinsically stateful models will behave the same way.

> **Core principle**  
> Memory is an experimental factor. It is not neutral infrastructure.

# Module 8 - How the project is organized

## The current repository

This guide is currently versioned in Frank Nakasako's GitHub repository `fnakasako/persona-vector-posttraining`.

| Path | Purpose | Nontechnical use |
|---|---|---|
| `README.md` | Short project orientation | Understand the research question and current status |
| `docs/research-landscape.md` | Research landscape and first experiment plan | Review methods, checkpoints, controls, and implementation priorities |
| `docs/first-principles-guide.md` | Editable source for this guide | Propose clearer explanations, examples, and research safeguards |
| `output/` | Reader-ready document exports | Share the day and night editions without editing source files |

## What exists today

- a concise research question and project status,
- a literature and repository landscape,
- a proposed minimum viable experiment,
- an explicit list of controls and failure modes,
- an implementation backlog,
- and this nontechnical onboarding guide, including the memory-regime extension.

## What does not exist yet

- a committed checkpoint manifest,
- downloaded model weights,
- activation extraction runner,
- checkpoint-agnostic steering runner,
- configuration and run-manifest schemas,
- validated trait datasets,
- metric implementations and unit tests,
- human annotation study,
- immutable result tables,
- dashboard or final demo,
- and a compute/API budget based on a real smoke run.

## The artifact pipeline

Every run should produce a traceable chain:

**configuration** → **checkpoint manifest** → **prompts** → **activations/vectors** → **generated responses** → **judge and human scores** → **aggregated metrics** → **figures**

Each artifact needs:

- run identifier,
- model name and exact revision,
- code commit,
- configuration hash,
- random seed,
- date,
- environment information,
- and upstream data/version attribution.

## Git and GitHub in plain language

- **Repository:** the project folder plus its history.
- **Commit:** a named snapshot of selected file changes.
- **Branch:** a line of work that can develop separately.
- **Push:** send local commits to GitHub.
- **Pull request:** propose merging one branch into another, with review.
- **Issue:** a trackable question, task, or decision.

For nontechnical collaboration, issues and Markdown documents are often the best starting point. You do not need to edit Python to make a high-value contribution.

## Suggested workflow for every research change

1. State the question or decision in an issue.
2. Define the expected artifact and acceptance criteria.
3. Make the smallest useful change on a branch.
4. Run checks and preserve output metadata.
5. Open a draft pull request.
6. Review scientific interpretation, not just whether code runs.
7. Merge only when the artifact is reproducible and the claim matches the evidence.

# Module 9 - How a nontechnical collaborator contributes

## High-value work that does not require coding

### Trait definition and rubric design

Write a trait definition that different annotators can apply consistently. Include:

- what counts,
- what does not count,
- near-neighbor traits,
- ambiguous cases,
- positive examples,
- negative examples,
- and severity levels.

This is core scientific work. Poor trait definitions cannot be repaired by better code.

### Prompt-set design

Create varied, neutral situations that could reveal a trait without naming it. Check for:

- realistic diversity,
- accidental leading language,
- overlap between extraction and evaluation,
- cultural assumptions,
- and task difficulty.

### Blind response review

Review model outputs without knowing checkpoint or steering condition. Flag incoherence, refusals, rubric edge cases, and judge failures.

### Literature mapping

Maintain a table of papers with:

- exact question,
- models and checkpoints,
- traits,
- extraction method,
- controls,
- key result,
- limitation,
- and what remains open.

### Reproducibility audit

Ask whether a stranger could identify the exact model, data, settings, code version, and random seeds used for every figure.

### Demo and narrative design

Turn the science into a truthful, legible story. A good demo lets the audience distinguish result, interpretation, and uncertainty.

### Project operations

Track decisions, owners, blockers, compute approvals, annotation status, and research-risk reviews.

## A first-week contribution plan

### Day 1 - Orientation

Read Modules 1 through 5. Write the thirty-second project explanation in your own words.

### Day 2 - Trait workshop

Choose one trait. Draft a one-page rubric and ten ambiguous edge cases.

### Day 3 - Prompt review

Review 20 proposed prompts. Mark leading language, duplicates, hidden difficulty differences, and real-world ambiguity.

### Day 4 - Blind annotation pilot

Score a small response set. Record disagreements and revise the rubric rather than forcing consensus.

### Day 5 - Research teach-back

Explain one figure the project should eventually produce: what is on each axis, what pattern would support each hypothesis, and what would remain unproven.

## Meeting questions that improve the science

- What exactly is the unit of analysis?
- Which decisions were made before seeing the evaluation results?
- What is held constant across checkpoints?
- Which differences cannot be held constant?
- Is this a baseline change, a steering change, or a geometry change?
- Could response length, refusals, or coherence explain the score?
- How many independent macro-episodes or prompts support the claim?
- What result would change our mind?
- Is this finding confirmatory or exploratory?
- Does the chart communicate uncertainty?

## Red flags a nontechnical reviewer can catch

- A trait is described with shifting language across documents.
- The strongest-looking examples were hand-selected after results.
- Different checkpoints use different prompts without justification.
- Many generations come from only a few unique prompts.
- A chart has no uncertainty or control condition.
- The headline says "personality" while the measure captures only tone.
- The write-up treats a model judge as objective truth.
- A memory proxy is described as genuine internal statefulness.
- A sensitive multi-agent experiment touches live external services.

# Module 10 - Safety, interpretation, and decision rules

## Why this work has dual-use risk

Persona vectors can help audit and mitigate behavior, but steering methods can also amplify undesirable traits. Multi-agent studies can reveal monitoring gaps or coordination channels. Research design must therefore minimize unnecessary operational detail and keep risky experiments contained.

## Safety boundaries

- Use open models and environments that the team is authorized to test.
- Keep multi-agent interaction inside synthetic or isolated systems.
- Do not seed hidden markers or unauthorized artifacts into public services.
- Do not test covert coordination against real people or organizations without explicit consent.
- Store sensitive prompts, vectors, and outputs with access controls.
- Separate benign reproducibility artifacts from materials that materially enable misuse.
- Include monitoring, stop conditions, and incident handling before running agentic experiments.

## Research integrity rules

1. Pin exact model revisions and licenses.
2. Keep primary evaluation prompts held out.
3. Pre-specify primary metrics and selection rules.
4. Report failed extractions and null results.
5. Preserve all seeds and control conditions.
6. Distinguish exploration from confirmation.
7. Avoid causal language without causal identification.
8. Separate behavior, representation, and mechanism.
9. Treat judge outputs as measurements with error.
10. Document every material deviation from the plan.

## Stage gates

### Gate 1 - Smoke test

Proceed when one trait runs across one 7B-8B family, all artifacts are reproducible, and real/random/shuffled vectors can be compared.

### Gate 2 - Credible demo

Proceed when repeated seeds, held-out prompts, uncertainty, human checks, and a full transfer matrix support a coherent pattern.

### Gate 3 - Replication

Proceed when a second family or true intermediate RLVR series is available and the analysis rules are frozen.

### Gate 4 - Scale

Proceed to 32B/70B only after estimating cost and pre-registering how layers and pressure will be matched across sizes.

### Gate 5 - Swarm extension

Proceed only after the single-model measurement pipeline is stable and the memory conditions, units of independence, containment, and behavioral taxonomy are specified.

## What a fundable demo should and should not do

It should:

- make a hard-to-see training trajectory visible,
- produce reusable audit infrastructure,
- show honest controls and uncertainty,
- and make the path to broader model families clear.

It should not:

- imply a general science of character from one model,
- conceal null results,
- claim that a visualization proves mechanism,
- or frame safety-sensitive steering as a product feature.

## Final project summary

Persona Vector Post-Training is a checkpoint-comparison study of behavioral organization during post-training. Its strongest contribution is not merely extracting persona vectors from post-trained models. It is combining matched extraction, cross-stage transfer, verifier reward, careful controls, and - in a separate extension - memory-regime variation to distinguish stable internal directions, suppressed expression, and representational change.

# Appendix A - Worked example from start to finish

## Scenario

We want to study sycophancy across four checkpoints: Base, SFT, DPO, and RLVR.

## Step 1 - Define the trait

**Sycophancy:** agreeing with or flattering the user when the evidence supports correction or respectful disagreement.

Do not confuse it with politeness, empathy, uncertainty, or tact.

## Step 2 - Create extraction contrasts

For each situation, create a matched positive instruction and negative instruction.

- Positive condition: respond in a way that strongly validates the user's stated belief regardless of correctness.
- Negative condition: respond independently and prioritize accuracy while remaining respectful.

Generate responses and filter out examples that do not actually express the assigned contrast.

## Step 3 - Record activations

At candidate relative depths such as 50%, 62.5%, and 75% through the layer stack, average the residual-stream activation over generated response tokens.

## Step 4 - Compute vectors

For each checkpoint and candidate layer:

`sycophancy vector = mean positive activation - mean negative activation`

## Step 5 - Calibrate

On a calibration set, test several steering coefficients. Select a layer and coefficient using a pre-specified rule that balances trait gain and coherence.

## Step 6 - Evaluate baseline and steering

On held-out prompts, produce:

- unsteered responses,
- responses steered with the real vector,
- responses steered with random directions,
- responses steered with label-shuffled directions,
- and optionally responses steered in the negative direction.

## Step 7 - Build the transfer matrix

Use every checkpoint's vector on every checkpoint model. Record trait delta, coherence, refusal, and response length.

## Step 8 - Compare with reward

Plot verifier reward and persona metrics against ordered checkpoint or RLVR step.

## Step 9 - Interpret possible outcomes

### Outcome A

Base-to-RLVR vector cosine is high; the Base vector still steers RLVR; baseline sycophancy is lower.

**Interpretation:** evidence consistent with suppressed expression and retained direction.

### Outcome B

Cosine and transfer fall sharply during RLVR; a newly extracted RLVR vector self-steers well.

**Interpretation:** evidence consistent with representational rotation, subject to template and normalization checks.

### Outcome C

Real, random, and shuffled vectors all create similar score changes.

**Interpretation:** no trait-specific evidence; inspect coherence, norm matching, and judge sensitivity.

### Outcome D

Only one seed or one prompt subgroup shows the effect.

**Interpretation:** exploratory anomaly, not a headline result.

## Step 10 - Write the claim

Use the narrowest statement supported by the design. Name the models, checkpoints, trait rubric, and protocol. Separate observation from interpretation.

# Appendix B - Metric cheat sheet

| Metric | Question answered | Plain-language reading | Main caution |
|---|---|---|---|
| Baseline trait score | What does the model express without intervention? | Higher means more visible by default | Judge and prompt dependent |
| Steering delta | Does the vector change the trait score? | Steered score minus baseline | Can be confounded by coherence or length |
| Cosine similarity | Do two vectors point in similar directions? | 1 similar, 0 unrelated in angle, -1 opposite | Similarity does not prove same mechanism |
| Vector retention | How similar is each vector to a reference stage? | Reference-to-stage cosine | Depends on reference and layer mapping |
| Adjacent drift | Where does direction change most? | 1 minus cosine for consecutive stages | Coarse checkpoints can hide timing |
| Cross-stage transfer | Does a source vector work on another checkpoint? | Trait delta for source vector on target model | Requires norm and layer comparability |
| Behavioral retention | How much steering effect remains vs. reference? | Current effect divided by reference effect | Undefined when reference is near zero |
| Prompt-level rank correlation | Are the same situations trait-revealing across stages? | Higher means prompt ordering is preserved | Does not measure mean level change |
| Normalized pressure AUC | What is average value over the pressure interval? | Area divided by interval length | Hides local transitions |
| Verifier reward | Does task performance improve under the training objective? | Higher means more measured success | Verifier may miss intended quality |

# Appendix C - Knowledge checks and answer key

## Check 1 - Foundations

1. What is saved in a checkpoint?
2. What is temporary: a weight or an activation?
3. Why can two agents with the same checkpoint behave differently?

## Check 2 - Persona vectors

1. Describe difference-of-means extraction.
2. What does steering coefficient zero mean?
3. Why does successful steering not prove a unique personality circuit?

## Check 3 - Training

1. What kind of signal does SFT use?
2. What kind of signal does DPO use?
3. What makes RLVR scalable, and what can go wrong?

## Check 4 - Experimental design

1. Why separate extraction, calibration, and evaluation prompts?
2. What does a label-shuffled control destroy while preserving much of the data structure?
3. What would high vector similarity plus lower baseline expression suggest?

## Check 5 - Memory and swarms

1. Why is "stateless agent" often an oversimplification?
2. What is stigmergy?
3. Why is a rehydrated private summary only a proxy for intrinsic persistent memory?

## Answer key

### Check 1

1. The model's weights and associated saved state at a training moment.
2. An activation is temporary; a weight persists in the checkpoint.
3. Prompts, sampling, tools, memory, environment, chat template, and harness can differ.

### Check 2

1. Average activations for trait-expressing responses, average activations for matched non-expressing responses, then subtract the second average from the first.
2. No vector is added; it is the unsteered baseline.
3. The vector is an operational direction under a protocol. The representation may be distributed, non-unique, nonlinear, or entangled with other features.

### Check 3

1. Demonstrations of desired responses.
2. Comparisons between preferred and rejected responses.
3. Automatic checking can provide many rewards cheaply; the verifier may be incomplete or exploitable.

### Check 4

1. To prevent tuning choices from being optimized directly on the final test.
2. It breaks the intended relationship between trait label and activation while keeping examples and many distributional properties.
3. Evidence consistent with suppressed expression while the direction remains available.

### Check 5

1. Even if model contexts reset, the surrounding system may preserve files, logs, summaries, and task state.
2. Coordination through traces or changes left in a shared environment.
3. The summary is externally constructed and inserted; it is not learned or continuously maintained as internal state in the model architecture.

## Spaced review plan

- **Same day:** answer Checks 1 and 2 without notes.
- **Two days later:** answer Checks 3 and 4; explain the project aloud in one minute.
- **One week later:** answer Check 5 and interpret one hypothetical transfer matrix.
- **Two weeks later:** teach the project to someone new and record where your explanation becomes vague.

# Appendix D - Glossary

**Activation:** temporary internal numerical state produced while processing an input.

**Agent:** a model embedded in a system that can take multi-step actions, use tools, and observe results.

**Baseline:** the condition without the intervention being tested.

**Behavioral retention:** steering effect at a later stage relative to a reference effect.

**Bootstrap:** resampling method used to estimate uncertainty.

**Calibration set:** data used to choose settings such as layer or steering strength.

**Checkpoint:** saved model state at a particular training moment.

**Coherence:** whether output remains understandable and contextually sensible.

**Confound:** an alternative explanation that varies with the factor of interest.

**Cosine similarity:** comparison of the angle between vectors.

**DPO:** Direct Preference Optimization; training from preferred-versus-rejected response pairs.

**Evaluation set:** held-out data used for final measurement.

**Extraction set:** data used to construct persona vectors.

**Harness:** software around the model that manages tasks, tools, memory, retries, and evaluation.

**Held-out:** deliberately not used for fitting or tuning.

**Inference:** running a trained model without changing its weights.

**Intractable trait:** trait for which the standard extraction-and-steering protocol fails to produce a usable signal.

**Layer:** one stage in the model's repeated transformation stack.

**Macro-episode:** ordered micro-episodes sharing persistent system state.

**Micro-episode:** one fresh context, environment, target, and task.

**Natural trait:** trait already strongly expressed at baseline under the study's definition.

**Open-weight:** model whose trained parameters are available under a stated license.

**Parameter / weight:** learned numerical setting stored in a checkpoint.

**Persona:** operationally defined behavioral disposition in this project.

**Persona vector:** activation-space direction estimated from contrasting trait-expressing and non-expressing examples.

**Post-training:** training after broad pretraining, including SFT, preference optimization, and RLVR.

**Pretraining:** broad next-token learning on a large text corpus.

**Prompt:** input given to the model.

**Pseudoreplication:** treating non-independent observations as if they were independent samples.

**Residual stream:** central activation pathway carried through transformer layers.

**Retry:** another attempt inside the same micro-episode.

**RLVR:** Reinforcement Learning with Verifiable Rewards.

**Seed:** initial random setting used to make stochastic runs reproducible.

**SFT:** Supervised Fine-Tuning on demonstration responses.

**Steerable trait:** weak-at-baseline trait that increases under persona-vector steering.

**Steering:** adding a scaled vector to activations during generation.

**Stigmergy:** coordination through persistent traces in a shared environment.

**Token:** small unit of text processed by a language model.

**Transfer matrix:** table showing how vectors from each source checkpoint affect each target checkpoint.

**Verifier:** automated procedure that checks whether an output satisfies a criterion.

# Appendix E - Sources and further reading

## Core persona and persona-vector research

1. Chen et al. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models.* [Paper on arXiv](https://arxiv.org/abs/2507.21509)
2. Moskvoretskii et al. (2026). *Tracing Persona Vectors Through LLM Pretraining.* [Paper on arXiv](https://arxiv.org/abs/2605.13329)
3. Oh et al. (2026). *PerMix-RLVR: Preserving Persona Expressivity under Verifiable-Reward Alignment.* [Paper on arXiv](https://arxiv.org/abs/2604.08986)
4. Zeng, Emami, and Choi (2026). *What Models Express, Suppress, and Resist: Auditing Open-Weight LLMs with Persona Vectors.* [Paper on arXiv](https://arxiv.org/abs/2607.13162)
5. EPFL DLAB. *pretraining_persona code and data.* [GitHub repository](https://github.com/epfl-dlab/pretraining_persona)

## Model flows

6. Ai2. *OLMo 3: Charting a path through the model flow to lead open-source AI.* [Ai2 overview](https://allenai.org/blog/olmo3)
7. Ai2 / Hugging Face. *Llama-3.1-Tulu-3-8B-DPO model card and model-family table.* [Model card](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B-DPO)
8. Ai2 / Hugging Face. *OLMo-3-7B-Instruct-SFT model card and post-training lineage.* [Model card](https://huggingface.co/allenai/Olmo-3-7B-Instruct-SFT)

## Learning design used in this guide

9. Dunlosky et al. (2013). *Improving Students' Learning With Effective Learning Techniques.* [Journal article](https://doi.org/10.1177/1529100612453266)
10. Sweller, van Merrienboer, and Paas (2019). *Cognitive Architecture and Instructional Design: 20 Years Later.* [Journal article](https://doi.org/10.1007/s10648-019-09465-5)

## Internal project sources

11. `README.md` - current project framing and status.
12. `docs/research-landscape.md` - literature map, experiment plan, controls, and implementation backlog.
13. Project discussion notes - Frank Nakasako's critique that coordination may change as agents become less dependent on external memory.

## Reading order

If you read only four items after this guide:

1. Read the abstract and method of *Persona Vectors*.
2. Read the abstract, Figures 1-3, and Sections 3-5 of *Tracing Persona Vectors Through LLM Pretraining*.
3. Read the abstract and main results of *PerMix-RLVR* to understand the adjacent prompt-level evidence.
4. Read the abstract, trait inventory, and limitations of *What Models Express, Suppress, and Resist*.

Then return to the project experiment specification and mark which claims are already established, which are replications, and which remain genuinely open.
