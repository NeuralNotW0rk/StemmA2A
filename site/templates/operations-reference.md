---
title: Operations reference
editUrl: https://github.com/NeuralNotW0rk/StemmA2A/edit/main/site/templates/operations-reference.md
---

<!-- template:
  Template for site/src/content/docs/user-guide/operations-reference.md. The field lists come from
  the operation and adapter configs: run backend/scripts/generate_operations_reference.py after
  editing this file or any config. Paths (images, links) are relative to the generated page.
  Directives: operations-table, fields: KEY, covers: KEY[, KEY] (see the script's docstring).
-->

Operations are what you run on nodes. Open one from a node's radial menu or from the
**Operations…** palette. The fields below are generated from the same configs the app builds its
forms from, so they match what the app shows.

Hover over any field in the app to see its explanation in the tip view, the panel in the
bottom-left corner; it's the same text as below. Some fields only appear in certain cases: a field
that an attached node makes irrelevant (such as an initial latent) is hidden, and one that another
setting makes irrelevant is greyed out.

<!-- operations-table -->

---

## generate

### Stable Audio Tools

Stable Audio models come in two families, and some fields depend on which one the model belongs to.
**K-diffusion** covers v-objective models such as Stable Audio Open 1.0. **Rectified flow** covers flow
models such as Stable Audio 3, including distilled (`rf_denoiser`) models built to finish in a few steps.

<!-- fields: stable_audio_tools.generate -->

The CFG interval, rescale, norm threshold and APG controls apply to both families. They only act when
CFG Scale is above 1.

### StyleGAN2

<!-- fields: stylegan2.generate -->

### Hugging Face Language Model

Text models generate a text node. The completion is stored as the node's file and the prompt is
kept in its settings, so **Replicate** reopens the form with the same prompt.

<!-- fields: hf_causal_lm.generate -->

### Gratings

When a model is selected, **Gratings (Optional)** lets you stack gratings onto the generation.
Each grating has these settings:

- **Strength**: 1 applies the grating as authored, 0 disables it, a negative value inverts it, and a
  value above 1 exaggerates it.
- **Kernel parameters**: for bending gratings.
- **Target**: *All Channels*, *Explicit Channels*, or *Unsupervised Clustering*. The clustering
  option only appears if the grating was created with feature clustering.

Gratings are applied in the order they're listed.

![Generate form with a grating added](../../../assets/screenshots/generate-with-grating.png)

### Generating from an individual

When you run Generate on an individual, the panel first shows **Lineage Exemplars**. This is a list of
every exemplar setting (prompt, seed, steps and so on) already used anywhere in that individual's
ancestry. Nearer ancestors are listed first. Each entry shows how many of the selected individuals
still lack an exemplar with those settings. Tick the entries you want and click **Generate N Exemplars**,
or click **Add New Exemplar…** to start from a prefilled form instead.

<!-- screenshot needed: lineage-exemplars.png (Lineage Exemplars list) -->

---

## invert

Turns an existing clip or image into something the model can regenerate.

### Stable Audio

Produces a **latent** from an audio clip. Attach it to Generate's **Initial Latent** to regenerate or
edit the sound; generation reuses the inversion's steps and noise range automatically. K-diffusion
models are inverted by tracing an ODE from Sigma Min to Sigma Max. Rectified-flow models use
stable-audio-tools' RF-Inversion.

<!-- fields: stable_audio_tools.invert -->

### StyleGAN2

Runs pivotal tuning inversion (PTI). It finds a **latent** (the pivot) and trains a small LoRA
**grating** so that generating from the pivot with that grating applied reproduces the image. The source
is center-cropped to a square and resized to the model's resolution.

<!-- fields: stylegan2.invert -->

---

## wrap_individual

Wraps an artifact you like (the *precursor*) as a generation-0 individual. The precursor becomes the
individual's first exemplar. A gen-0 genome has no effect yet, so the individual sounds like the
unmodified model until you scatter it.

<!-- fields: wrap_individual -->

You don't have to wrap first: **Scatter** on an audio or text node wraps it automatically.

---

## scatter

Creates mutated children from one parent individual. Scatter only mutates; it never crosses
genomes. To breed from several individuals, use [recombine](#recombine). The children go into a group
named **Scatter (Gen N)**.

<!-- fields: scatter -->

---

## recombine

Breeds a new generation from scored parents. It selects parents, crosses over their genomes and
applies light mutation. Each pair of parents produces one child, so ten children come from ten separate
pairings. The children go into a group named **Recombination (Gen N)**.

<!-- fields: recombine -->

---

## express

Writes the genome of each selected individual out as a standalone **grating** named *Expressed …*,
placed inside the individual. You only need this to keep or share the modification as a file.
Generation from an individual works without expressing it first. Switched-off layers stay off in the
grating, and their stored weights aren't kept. Expressed gratings are content-addressed, so expressing
an individual again, or another individual with the same phenotype, reuses the existing grating.

<!-- fields: express -->

---

## bake

Merges individuals and gratings into their base model's weights and adds the result as a new model,
linked from its sources by **baked into** edges. The baked model needs no gratings: generating from it
gives what generating from the sources gave, and its folder works outside StemmA2A wherever a model of
its kind does. Each baked folder records its sources in `stemma2a_bake.json`. Only Hugging Face
language models can be baked so far.

Bakes only weight changes (LoRA and DoRA). A source that bends activations (erode, ablate and so on)
fails the bake, since no checkpoint can reproduce it.

<!-- fields: bake -->

---

## export_model

Copies a model's folder out of the project, to a new folder inside a Destination you choose. The
project keeps models under names made from their contents, so this is the way to get a baked model
out for use elsewhere, for example to convert it for WebLLM. Only models stored as a folder (Hugging
Face language models, imported or baked) can be exported. Export never
overwrites: it stops if the folder already exists.

<!-- fields: export_model -->

---

## Audio processing

Each of these takes a **Source Audio** node and produces new audio, linked to the source. Mono audio
comes out as stereo, and everything is resampled to 48 kHz. Files are written as 16-bit WAV, so any
sample pushed past full scale is clipped.

### gain

<!-- fields: gain -->

### normalize

<!-- fields: normalize -->

### mix

Layers several audio nodes into one, all starting together. Start it from a group of audio to mix
the whole group, or from one audio node and add the rest in the form. The mix is linked to every
source.

<!-- fields: mix -->

### slice

<!-- fields: slice -->

### librosa_onset_slice

<!-- fields: librosa_onset_slice -->

---

## Model bending (Bend)

<!-- covers: create_grating -->

Bend isn't on the Operations list. It has its own panel, opened from a model's radial menu
(**Bend**). See [Workflows → Bend a model](workflows.mdx#bend-a-model).

| Field | Default | Notes |
|---|---|---|
| Target Model | the model you opened Bend from | |
| Grating Name | layer and kernel | For example `conv1.conv [erode]` |
| Target Layer | the first layer | The layer whose output is changed |
| Bending Kernel | Erode | Erode, Dilate, Scale, Rotate and Translate need a layer with 2D spatial output and are disabled otherwise. Scalar Multiply and Ablate work on any layer. |
| Precompute Feature Clustering | off | Groups the layer's channels so one group can be bent at a time |
| Number of Clusters | 5 | 2–20. Greyed out until clustering is on. |

<!-- The import forms are documented in Workflows → Import a model -->
<!-- covers: stable_audio_tools.import, stylegan2.import, hf_causal_lm.import -->
