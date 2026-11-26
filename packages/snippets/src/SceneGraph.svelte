<script lang="ts">
  // Tokens first: the graph's Style.ts reads CSS variables when its module is evaluated
  import '../../../src/renderer/src/assets/tokens.css'
  import ParameterGraph from '../../../src/renderer/src/components/graph/ParameterGraph.svelte'
  import { loadScene, type LoadedScene } from './scene'
  import { installMockApi } from './mock-api'

  interface Props {
    // URL of a scene.json written by backend/scripts/export_scene.py
    src: string
    // CSS height of the embed
    height?: string
    caption?: string
  }

  let { src, height = '28rem', caption }: Props = $props()

  let scene = $state<LoadedScene | null>(null)
  let loadError = $state<string | null>(null)
  let nowPlaying = $state<{ label: string; url: string } | null>(null)

  $effect(() => {
    const url = src
    let cancelled = false
    scene = null
    loadError = null
    loadScene(url)
      .then((loaded: LoadedScene): void => {
        if (cancelled) return
        installMockApi(loaded)
        scene = loaded
      })
      .catch((error: unknown): void => {
        if (cancelled) return
        console.error(error)
        loadError = error instanceof Error ? error.message : String(error)
      })
    return (): void => {
      cancelled = true
    }
  })

  function handleAudioSelect(data: unknown): void {
    if (!scene || typeof data !== 'object' || data === null) return
    const node = data as { id?: string; name?: string; alias?: string }
    if (!node.id) return
    const url = scene.audioUrls[node.id]
    if (!url) {
      throw new Error(`Scene "${scene.name}" has no clip for audio element ${node.id}`)
    }
    nowPlaying = { label: node.alias || node.name || node.id, url }
  }
</script>

<figure class="scene-graph">
  <div class="frame" style:height>
    {#if scene}
      <ParameterGraph
        graphData={scene.graph}
        operations={scene.operations}
        fitPadding={{ top: 24, bottom: 24, left: 24, right: 24 }}
        onaudioSelect={handleAudioSelect}
      />
    {:else if loadError}
      <p class="status error">Couldn't load this example: {loadError}</p>
    {:else}
      <p class="status">Loading example…</p>
    {/if}
  </div>
  <div class="player">
    {#if nowPlaying}
      <span class="label">{nowPlaying.label}</span>
      <!-- svelte-ignore a11y_media_has_caption -->
      <audio controls autoplay src={nowPlaying.url}></audio>
    {:else}
      <span class="hint">Click an audio node to play it.</span>
    {/if}
  </div>
  {#if caption}
    <figcaption>{caption}</figcaption>
  {/if}
</figure>

<style>
  .scene-graph {
    margin: 1.5rem 0;
  }

  .frame {
    display: flex;
    flex-direction: column;
    border: 1px solid var(--color-border-glass-1);
    border-radius: 0.5rem;
    overflow: hidden;
    background: var(--color-background-dark);
    color: var(--color-text);
  }

  .status {
    margin: auto;
    padding: 1rem;
    color: var(--color-text-overlay-secondary);
  }

  .status.error {
    color: var(--color-error);
  }

  .player {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    min-height: 3rem;
    margin-top: 0.5rem;
  }

  .player audio {
    flex: 1;
    min-width: 0;
  }

  .label {
    font-weight: 600;
    white-space: nowrap;
  }

  .hint,
  figcaption {
    font-size: 0.875rem;
    opacity: 0.75;
  }
</style>
