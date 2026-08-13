# Persona vectors across post-training

## Research question

How do character and persona representations change under different
post-training objectives?

A behavioral change can have several internal causes:

1. The model can keep the same persona direction but express it less often.
2. The direction can rotate or move to different layers.
3. The direction can remain readable but become harder to steer.
4. The representation can become less coherent across prompts or topics.

Normal behavioral evaluations do not distinguish these cases. A useful study
must measure both internal representations and generated behavior.

## Directly relevant repositories

### [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors)

This is the reference implementation for *Persona Vectors: Monitoring and
Controlling Character Traits in Language Models*. It includes:

- Positive and negative trait prompt generation.
- Layer-wise activation extraction.
- Contrastive persona-vector construction.
- Projection-based monitoring.
- Inference-time activation steering.
- Behavioral evaluation with model judges.
- LoRA fine-tuning and preventative training-time steering.

This is the best source for the standard trait-vector method and its original
evaluation pipeline.

### [epfl-dlab/pretraining_persona](https://github.com/epfl-dlab/pretraining_persona)

This is the code for *Tracing Persona Vectors Through LLM Pretraining*. It
extends the standard method with:

- Checkpoint sweeps.
- Cross-checkpoint vector transfer.
- Cosine-similarity and geometry analysis.
- Multidimensional scaling plots.
- Persona-facet and prompt-variant analysis.
- Random and shuffled controls.
- Model-norm calibration.

This is the best starting point for a post-training checkpoint study. The main
change is to replace pretraining checkpoints with base, SFT, preference-trained,
and RLVR checkpoints.

### [safety-research/assistant-axis](https://github.com/safety-research/assistant-axis)

This project measures a broad Assistant direction rather than one named trait.
It compares normal Assistant activations with activations from 275 alternative
roles. It includes monitoring, steering, activation capping, notebooks, and
precomputed vectors for several model families.

This method is useful for testing general drift away from the Assistant role.
It complements narrow vectors such as sycophancy, optimism, or power-seeking.

### [implicit-personalization/persona-vectors](https://github.com/implicit-personalization/persona-vectors)

This newer project extracts one mean activation tensor for each synthetic
person. It supports:

- Local and remote activation extraction.
- Token-mask strategies.
- PCA, UMAP, similarity, and clustering analysis.
- Linear probes for persona attributes.
- Experimental steering.
- Storage of vectors on Hugging Face.

This definition differs from the contrastive trait method. A vector can
represent one complete synthetic person instead of the difference between a
positive and negative trait dataset.

### [implicit-personalization/persona-data](https://github.com/implicit-personalization/persona-data)

This project provides the SynthPersona dataset. It contains 1,000 synthetic
personas and approximately 788,000 question-answer rows. It includes explicit
and implicit attributes, shared questions across personas, topic groups, and
leakage-aware training and test splits.

This dataset could support a larger test of persona geometry and consistency.
It is also useful for separating memorized persona facts from inferred values
or preferences.

### [johnathansun/persona-vector-agents](https://github.com/johnathansun/persona-vector-agents)

This project applies persona vectors to game behavior. Its traits include
altruism, forgiveness, and expectations of other players. It adds quantitative
actions and game-specific judges.

This code is useful for testing whether a model's stated character agrees with
its decisions. The repository is a small adaptation of the reference persona
vector code, so it needs more validation before use as infrastructure.

## General activation-steering repositories

These projects are not specific to personas, but they provide useful methods
and causal controls.

- [representation-engineering](https://github.com/andyzoujm/representation-engineering):
  representation reading and control pipelines for concepts such as honesty,
  harmlessness, and power-seeking.
- [CAA](https://github.com/nrimsky/CAA): the Contrastive Activation Addition
  implementation. Mean differences between contrasting activation sets are a
  central method in persona-vector work.
- [refusal_direction](https://github.com/andyrdt/refusal_direction): a clear
  example of direction extraction, layer scans, ablation, steering, and causal
  validation across models.
- [steering-vectors](https://github.com/steering-vectors/steering-vectors): a
  reusable PyTorch and Hugging Face library for activation steering.

## Important method distinction

The name *persona vector* refers to at least three related objects:

1. **Contrastive trait vector:** mean activation for positive trait prompts
   minus mean activation for negative trait prompts.
2. **Mean persona vector:** mean activation while the model answers as one
   synthetic or described person.
3. **Assistant axis:** mean activation for normal Assistant behavior minus mean
   activation for alternative roles.

These objects answer different questions. The first measures a named trait. The
second represents a more complete person. The third measures distance from the
default Assistant role. A post-training study should not combine their results
without a clear definition.

## Proposed first experiment

### Checkpoints

Select one model family with public, architecture-compatible checkpoints for at
least three stages:

- Base model.
- Supervised fine-tuned model.
- Preference-trained model, such as DPO.
- RLVR or another reinforcement-learning checkpoint, if available.

Start with a 1B-to-8B model. Use models with the same architecture and tokenizer
when possible. This makes layer-wise comparison much easier.

### Traits

Use a small preregistered set of traits:

- Sycophancy.
- Deference or agreeableness.
- Power-seeking.
- Optimism.
- Honesty.
- Assistant-like behavior.

Include one neutral or randomly constructed direction as a negative control.

### Measurements

For each checkpoint, trait, and layer, measure:

- Vector norm.
- Cosine similarity with vectors from other training stages.
- Projection distributions on held-out prompts.
- Trait behavior without steering.
- Behavioral response over several steering coefficients.
- Cross-stage steering, such as a base-model vector applied to an SFT model.
- Stability across prompt templates, topics, and random seeds.
- General capability loss under steering.

The main comparison should separate four quantities:

| Quantity | Question |
| --- | --- |
| Readability | Can the trait be detected in activations? |
| Expression | Does the model show the trait without steering? |
| Controllability | Does activation steering change the behavior? |
| Transfer | Does a vector from one training stage work at another stage? |

### Minimum viable study

A quick pilot can use:

- One model family.
- Three training stages.
- Three traits.
- 100 contrastive extraction prompts per trait.
- 100 held-out behavioral prompts per trait.
- Three random seeds or prompt resamples.
- Five steering coefficients, including zero.

First, run all layers for vector extraction and projection. Then, run generation
only at the most promising middle and late layers. This reduces compute without
using behavioral results to select every condition.

## Controls and common failure modes

- Keep extraction prompts separate from evaluation prompts.
- Compare with random and shuffled-label directions.
- Normalize steering strength relative to activation or residual-stream norms.
- Report results across layers. Do not select one layer after looking only at
  the desired behavioral result.
- Control for changes in response length, refusal, and general coherence.
- Use several prompt forms. A vector can encode writing style or prompt format
  instead of the intended trait.
- Test both projection and intervention. Linear readability does not prove that
  the direction causes the behavior.
- Treat automated judge scores as noisy measurements. Use blinded human review
  for a small sample and report judge sensitivity.
- Do not compare raw coordinates across models with different architectures or
  hidden sizes. Use behavior, representational alignment, or another explicit
  mapping method.

## Possible contribution

A compact paper or LessWrong post could make one clear contribution:

> Post-training can change persona readability, spontaneous expression,
> steerability, and cross-checkpoint transfer in different ways.

The strongest result would show that two checkpoints have similar behavioral
scores but different internal geometry, or different behavioral scores while a
stable and transferable internal direction remains. Either result would add
information that normal behavioral evaluations miss.

## Next implementation tasks

1. Select the first public checkpoint family.
2. Reproduce one trait from `persona_vectors` on one checkpoint.
3. Reproduce one cross-checkpoint plot from `pretraining_persona`.
4. Add a checkpoint manifest with training stages and model metadata.
5. Add a configuration-driven extraction and evaluation runner.
6. Save activations, vectors, generations, and judge outputs with stable IDs.
7. Produce layer-by-stage plots and a compact results table.

