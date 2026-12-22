---
title: Workflows
---

- [Import a model](#import-a-model)
- [Generate](#generate)
- [Bend a model](#bend-a-model)
- [Evolve a model](#evolve-a-model)
- [Bring in your own audio or images](#bring-in-your-own-audio-or-images)
- [Organize: groups, rooms, forks](#organize-groups-rooms-forks)
- [Export](#export)

---

## Import a model

Click **+ Import Model** in the toolbar. The panel has two tabs:

- **Local Files**: choose an **Adapter**, then fill in its fields.
  - **Stable Audio Tools** needs a Model Name, a Checkpoint File, a Config File, and optionally a Text
    Encoder Folder.
  - **StyleGAN2** needs a Model Name and a Checkpoint Path. Legacy `.pkl` checkpoints are supported.
  - **Hugging Face Language Model** takes either a Repo ID on the Hugging Face Hub (downloaded into
    your Hugging Face cache) or a local model folder. The folder must hold `config.json`,
    `.safetensors` weights and the tokenizer.
- **Shared Models**: pick a model the active engine has shared, and click **Import**. No file
  browsing is needed. To share a model, import it from local files once, then select it and click
  **Share with Engine** in Element details. With a remote engine, its files are uploaded first if the
  engine doesn't have them, which can take a while for large checkpoints.

Importing runs as a job. Large checkpoints take a while because the model is hashed to give it a
stable ID. When the job finishes, the model appears as a purple circle.

![Import Model, Shared Models tab](../../../assets/screenshots/import-model.png)

---

## Generate

1. Right-click a model and choose **Generate**.
2. Fill in the form. See [generate](operations-reference.md#generate) for what each field does.
3. Click **Run**. A job appears in the Jobs panel. When it finishes, the new audio, image or text node
   appears connected to the model.

**Batch generation:** switch any field that supports it into sequence mode with **+/−**, for example
seeds `1..8` or CFG `3, 5, 7`. One Run then starts a job for every combination, and the results go
into a single group. StemmA2A labels each member with what makes it different, for example
`seed: 3`.

**Variations:** right-click any generated node and choose **Replicate**. The original form reopens
with the node's settings filled in.

![A group of generated clips with auto labels](../../../assets/screenshots/generated-group.png)

---

## Bend a model

Bending applies a deterministic transform to one layer's activations. The result is saved as a
reusable **grating**.

1. Right-click a model and choose **Bend**.
2. Choose a **Target Layer**. The list shows each layer's address, type and shape.
3. Choose a **Bending Kernel**: Erode, Dilate, Scale, Rotate, Translate, Scalar Multiply or Ablate.
   Erode, Dilate, Scale, Rotate and Translate work on 2D feature maps, so they're only available for
   2D convolution layers, such as those in StyleGAN. Scalar Multiply and Ablate work on any layer.
4. Optionally tick **Precompute Feature Clustering**, which enables **Number of Clusters** (2–20). This
   groups the layer's channels by what they respond to, so you can bend one cluster at a time.
5. Click **Create Grating**. This runs as a job.

To use the grating, either generate from the grating node, or generate from the model and add the
grating under **Gratings (Optional)**. Use **Strength** to dial the effect up, down, or into reverse.

To bring in a grating made elsewhere, right-click the model and choose **Import Grating**, then pick
the `.safetensors` file. This runs as a job, which loads the model and checks that every part of the
grating fits it. If anything doesn't, the import fails and the job's error lists the layers that don't
match. Generate makes the same check, so a grating can't be used on a model it doesn't fit.

![Configure Model Bending panel](../../../assets/screenshots/bend-panel.png)

---

## Evolve a model

This is StemmA2A's main loop. You evolve **changes to the model**, judged by ear or by eye.

![An evolved lineage: gen-0 individual, scatter group, recombination group](../../../assets/screenshots/evolution-lineage.png)

1. **Pick a starting point.** Generate something you like with the model you want to evolve.
2. **Scatter it.** Right-click the audio (or text) node and choose **Scatter**. It is wrapped as a
   generation-0 individual automatically. You can also run **wrap_individual** first if you want to
   choose the LoRA rank, or to turn off **Bend Output Layer** for a lineage you'll bake for WebLLM.
   - Start with the defaults: **10** children at **σ = 0.1**.
   - With **Auto-Generate Exemplars** on, each child is rendered with the same prompt and seed as its
     parent's exemplar. Every difference you hear therefore comes from the model change.
3. **Listen and score.** Click the exemplars inside each child's box to play them. Right-click a child
   and choose **Score** to set its **Fitness Score**. You don't have to score every child: children
   you leave unscored use the *Default / Null Fitness* value in Recombine.
4. **Breed the next generation.**
   - **Scatter** again from a single favorite to explore around it.
   - **Recombine** a group or a selection of scored individuals to mix their traits.
5. **Audition more widely** (optional). Run **Generate Exemplar** on one or more individuals. The **Lineage
   Exemplars** list lets you render them with every prompt and seed their ancestors were judged on,
   so you can check that a change works across different material.
6. **Repeat** from step 3.
7. **Keep the result.** Use **Express** to save an individual as a standalone grating. You can also
   keep generating from the individual directly, with any prompt.

**Tips**

- An individual marked **[Duplicate]** produced exactly the same output as its ancestor, so its
  mutation had no audible effect.
- Use **Utilities → Hide Evolutionary Edges** when lineage edges clutter the view. Edges still show
  for whatever you select.

![Score popper on an individual](../../../assets/screenshots/score-popper.png)

---

## Bring in your own audio or images

1. Click **Add Source** and choose a folder. It appears as a blue folder node.
2. Right-click it and choose **Expand** to load its files as nodes inside a directory box.
3. Right-click the folder node and choose **Rescan** if the folder's contents change.

Imported audio can be used as **Initial Audio** for audio-to-audio generation, inverted into a
**latent**, or wrapped as a starting individual.

A file that was exported from StemmA2A keeps its history. When you import it again, it gets back its
original settings (prompt, seed and so on). It is also linked to the original artifact and the
artifact's inputs, if those are in the project.

---

## Organize: groups, rooms, forks

- **Groups**
  - Batch runs and evolutionary generations create groups automatically.
  - To make one by hand, right-click empty canvas and choose **Create Group**, then **Update Group** to
    add members.
  - You can also **Ctrl**+drag a node into or out of a group. A group only accepts nodes of the same
    type with the same prompt and the same inputs as its members.
- **Rooms**
  - Select some nodes and choose **Break Out** to move them into a room. This tidies the view without
    breaking any links.
  - Double-click the room to enter it, and use the breadcrumb to leave.
  - **Rejoin** puts the nodes back into the surrounding view.
  - Anything you create while inside a room is placed in that room.
- **Forks**
  - Break the nodes out into a room, then choose **Fork to Project** on the room. This copies the
    room's nodes, plus the models and ancestors they depend on, into a new project next to the
    current one. The app switches to the new project straight away. The **← Origin**
    button returns you to the original project.

<!-- screenshot needed: room-inside.png (Inside a room, with doorway nodes and breadcrumb) -->

---

## Export

- **One clip:** right-click an audio node and choose **Export**, then pick a file name. The formats
  are WAV, MP3 and OGG.
- **A group:** right-click the group and choose **Export Group**, then pick a folder. The files are
  named from their automatic labels, for example `c1_f1.5.wav`.
- **A model's files:** right-click a model and choose **Export Model**, then pick a Destination folder.
  The project stores models under names made from their contents, so this is how to get a baked
  model's folder out for use elsewhere. Only models stored as a folder can be exported this way.
- **A model setup:** select a model and click **Share with Engine** in Element details. Every project
  can then import it from the **Shared Models** tab.

Exported WAV files, and the files in a project's `generate/` and `process/` folders, record how they
were made. The record lives inside the file, where other software ignores it, and stays with the file
when it is copied or renamed. Converting the file to another format, or re-saving it in an audio
editor, usually removes it. Generated PNG images carry the same record.
