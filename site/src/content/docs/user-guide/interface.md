---
title: The interface
---

![The main window](../../../assets/screenshots/main-window.png)

The app has no native menu bar. Every command is in the in-app toolbar or on the right-click menus.

| Area | Position | What it shows |
|---|---|---|
| **Toolbar** | Top | Project menu, breadcrumb, view mode, import and utility actions |
| **Graph canvas** | Fills the window | The parameter graph |
| **Left panel** | Left, 320 px | One task panel at a time: an operation form, import, bending, confirmations, messages |
| **Tip view** | Bottom left, below the left panel | An explanation of whichever control the pointer is over or keyboard focus is on |
| **Jobs** | Top right | Background jobs. Shown only when there are jobs |
| **Element details** | Right | Properties of the selected node or edge |
| **Audio player** | Bottom center | Playback of the selected audio |
| **Image preview** | Bottom center | The selected image |

---

## Toolbar

![Toolbar with File menu open](../../../assets/screenshots/toolbar-file-menu.png)

- **File ▾** has *New Project...*, *Open Project...* and up to 10 **Recent Projects**.
  Click **×** next to a recent project to remove it from the list.
- **← Origin**: only shown in a forked project. It returns to the project the fork came from.
- **Breadcrumb**: shows the project name and, when you are inside a room, the path
  `Project › Room › Subroom`. Click any earlier crumb to go back up to it.
- **Engine ▾**: where models run, on this machine (**Local**) or on an engine service such as a GPU
  server (**Remote**). Projects always stay on this machine.
- **Refresh**: reloads the graph from the backend. The graph already updates when jobs finish, so this
  is only needed if the view looks out of date.
- **+ Import Model**: opens the [Import Model](workflows.md#import-a-model) panel, which adds a Stable
  Audio or StyleGAN2 model to the project. The checkpoint isn't copied; the model is identified by a
  hash of its contents.
- **Add Source**: links a folder of your own audio or images into the graph as a folder node. Nothing
  is copied. See [Bring in your own audio or images](workflows.md#bring-in-your-own-audio-or-images).
- **Utilities ▾**:

  | Item | Effect |
  |---|---|
  | Update Embeddings | Recomputes the similarity embeddings and spring edges. Runs as a job. |
  | Update Labels | Re-derives automatic group and member labels. |
  | Repair Edges | Rebuilds structural edges from each node's recorded context. |
  | Clean Up Project Files... | Lists files in `generate/`, `process/` and `cache/` that no element uses any more. **Move to Trash** moves them to the project's `.trash/` folder. From there each batch can be restored, or deleted permanently to free the space. Disabled while jobs are running. |
  | Appearance... | Opens the [Appearance](#appearance) panel: light or dark theme, and graph colors. |
  | Hide/Show Evolutionary Edges | Hides the lineage edges between individuals. They reappear for the selected node. |
  | Hide/Show All Edges | Hides every edge except spring edges. Edges reappear for the selected node. |
  | Show/Hide Spring Edges | Shows or hides the similarity edges. |
  | Show/Hide Detailed Labels | Shows each node's name with its alias or prompt. Hold **Alt** to peek without turning it on. |
  | Show/Hide Edge Labels | Labels each edge with what it means, such as *generated*, *binds to* or *parent of*. Spring edges keep their own labels. |
  | Enable/Disable Chronological Layout | Lays generated items out from left to right in creation order. |

![Utilities menu](../../../assets/screenshots/toolbar-utilities.png)

---

## The graph

### Node types

These are the colors of the default palette in the dark theme. You can change them in the
[Appearance](#appearance) panel.

| Node | Looks like | Color |
|---|---|---|
| Model | Large circle, model icon | Violet `#885db6` |
| Grating | Circle, grating icon | Plum `#96407f` |
| Audio / Image | Small circle, audio or image icon. A favorite has a cyan ring. | Sky blue `#4c9ad2` |
| Latent | Small circle. The label is the prompt, with `x<strength>` on a second line. | Raspberry `#a8325f` |
| Individual | Box with a dashed coral border and DNA icon, labeled `name [fit: X]`. It contains the individual's exemplars. | Coral `#ff6b6b` |
| Duplicate individual | Box with a dotted, lighter-coral border and a `[Duplicate]` tag | Pale coral `#ffa8a0` |
| Group | Dark translucent box with a border in the color of its member type | Varies by member type |
| Source (folder) | Large circle, folder icon | Indigo `#3f49b5` |
| Directory | Box with an indigo border | Indigo |
| Room | Rounded box with a double grey border, labeled `Name · N inside` | Grey |

<!-- screenshot needed: node-types.png (Examples of each node type) -->

### Edges

Edges are arrows, colored by the type of their source node: violet from models, plum from
gratings, sky blue from audio and images, raspberry from latents, coral from individuals.
Some relations have their own style:

- **Dashed:** a grating's `binds_to` link to its model, and group membership.
- **Dotted coral:** `shares_phenotype` (duplicates) and `expressed_to` (an individual to its expressed grating).
- **Yellow, faint:** spring (similarity) edges, when they are shown. Thicker means more similar.

When an edge points into every member of a group, it is drawn as a single edge into the group box.

### Mouse and keyboard

| Action | Result |
|---|---|
| Hover over a node or edge | Explains what it is in the tip view |
| Click a node | Selects it and opens its details. Audio starts playing; an image opens in the preview card. |
| Click empty canvas | Clears the selection |
| Drag on empty canvas | Box-selects |
| Double-click a node | Zooms to the node |
| Double-click a room | Enters the room |
| Double-click empty canvas | Fits the whole graph in view |
| **Ctrl**+drag a node | Moves the node into a compatible group (highlighted green) or, dropped on empty canvas, out of its group |
| Right-click | Opens the radial menu: hold, move to an item, release |
| **Delete** / **Backspace** | Removes the selection, after a confirmation |
| **Space** | Plays or pauses audio |
| **Alt** (hold) | Shows detailed labels temporarily |
| **Esc** | Closes menus and cancels pick mode |

A group only accepts a node with the same type, the same prompt and the same inputs as its members.

![Ctrl-dragging a node into a compatible group](../../../assets/screenshots/ctrl-drag-group.png)

### The radial menu

Right-click a node to see the actions available for its type. While you move toward an item, the tip
view explains what it will do.

| Node | Actions |
|---|---|
| Model | Generate, Bend, Import Grating, Operations… |
| Grating | Generate, Operations… |
| Latent | Replicate, Generate, Operations… |
| Audio | Favorite, Replicate, Export, Operations… |
| Image | Favorite, Replicate, Operations… |
| Individual | Score, Scatter, Operations… |
| Group | Recombine, Update Group, Export Group, Operations… |
| Source | Expand |
| Room | Enter Room, Rename, Fork to Project, Rejoin |
| Empty canvas | Tidy, Fit, Create Group |
| Edge | Remove |

All nodes except rooms also have **Rename**, **Break Out** and **Remove**.
If the node you right-click is part of a multi-selection, the action applies to the whole selection.

**Replicate** reopens the operation that created a node, with that node's settings already filled in.
Use it to make variations.

![Radial menu on a model node](../../../assets/screenshots/radial-menu-model.png)

### The Operations palette

**Operations…** opens a searchable list of every operation that accepts the node.
Move with **↑/↓**, run with **Enter**, close with **Esc**.

![Operations palette](../../../assets/screenshots/operations-palette.png)

---

## Operation forms

Operation panels are built from the backend's form definitions. Some controls work the same across
all of them:

- **Tip view**: hover over a field, or move focus to it with the keyboard, to see what it does in the
  tip view at the bottom left. While you change a number, its current value is shown next to the
  field's name. In a dropdown, the tip explains the field and then the option currently selected,
  and with the list open, hovering an option explains that option before you pick it.
- **Hidden and greyed-out fields**: a field disappears when a node you've attached makes it
  irrelevant, such as Steps once an initial latent is attached. It's greyed out instead when another
  setting makes it irrelevant, so you can still see it.
- **Node fields**: click **Select** to pick a node on the graph. Valid targets get a green border and
  everything else dims. Click the field to center the chosen node in view, or **×** to clear it.
  **+** switches the field to a list, so you can run the operation on several nodes. Picking a group
  adds all of its members.
- **🎲 Randomize**: rolls a new random value, for example a seed.
- **Sequence mode (+/−)**: some fields accept a list of values such as `1, 2, 5..10:2`
  (`start..end:step`). The operation then runs once for **every combination** of the sequence
  values, and all the results go into one new group.

![Pick mode: candidates highlighted, the rest dimmed](../../../assets/screenshots/pick-mode.png)

---

## Appearance

**Utilities ▾ → Appearance...** changes how the app looks. Changes show on the graph right away, and
are saved on this machine for every project.

- **Theme**: **Dark**, **Light**, or **System** to follow your operating system.
- **Graph Palette**: a set of node and edge colors. **Rainbow Oak** is the default, and
  **Color-Blind Safe** uses Okabe and Ito's palette.
- **Nodes and Edges**, **Highlights**: click a color to change it. Your changes are kept separately for
  each palette. **Reset** puts one color back, and **Reset All Colors** puts back the whole palette.

---

## Jobs

Long-running work (generation, scatter, recombine, model import, export) runs as a **job**.
The Jobs panel lists running jobs first, then pending jobs, then finished jobs with the newest first.

| Status | Buttons |
|---|---|
| Running | **Stop** |
| Pending | **Cancel** |
| Succeeded | **View** zooms to the new node · **×** dismisses the job |
| Failed | **Details** shows the error and the Python traceback · **×** dismisses the job |

Use **Cancel All** and **Clear Completed** in the panel header to manage several jobs at once.

> **Stop** discards the job's result. Generation stops at its next step. Other jobs, such as scatter,
> recombine and some inversions, finish in the background first. Jobs queued behind a stopped job
> start once it has stopped.

You can't open or create another project while jobs are running. Wait for them to finish, or stop
the generation jobs, then try again.

The graph refreshes automatically when a job succeeds.

![Jobs panel with running, finished, and failed jobs](../../../assets/screenshots/jobs-panel.png)

---

## Element details

The right-hand panel shows every property of the selected element as a tree you can expand and
collapse. The most useful property is **context**: the exact operation and parameters that produced
the element. For models, the panel also has a **Share with Engine** button, which makes the model
available to every project from the **Shared Models** tab of Import Model.

![Element details for a generated audio clip](../../../assets/screenshots/element-details.png)

---

## Audio player

Selecting an audio node loads it and starts playback. The player has play/pause, a seek bar
(**←/→** seek 5 s when the bar has focus) and volume.

![Audio player](../../../assets/screenshots/audio-player.png)
