<script lang="ts">
  import {
    appearance,
    previewGraphColor,
    resetAllGraphColors,
    resetGraphColor,
    setGraphColor,
    setPalette,
    setThemePreference
  } from '../../utils/appearance.svelte'
  import {
    GRAPH_PALETTES,
    GRAPH_PALETTE_IDS,
    HIGHLIGHT_COLOR_ROLES,
    NODE_COLOR_ROLES,
    type ColorRoleInfo,
    type GraphColorRole,
    type GraphPaletteId
  } from '../../utils/graph-colors'
  import type { PanelMessage, ThemePreference } from '../../utils/types'

  interface Props {
    onerror: (error: PanelMessage) => void
  }

  let { onerror }: Props = $props()

  const THEMES: { value: ThemePreference; label: string; tip: string }[] = [
    { value: 'dark', label: 'Dark', tip: 'Light text on a dark background.' },
    { value: 'light', label: 'Light', tip: 'Dark text on a light background.' },
    {
      value: 'system',
      label: 'System',
      tip: 'Follows the light or dark setting of your operating system.'
    }
  ]

  let hasCustomColors = $derived(Object.keys(appearance.customColors).length > 0)

  function saved(change: Promise<void>): void {
    change.catch((error: unknown): void => {
      console.error('Failed to save the appearance:', error)
      onerror({
        title: 'Appearance Error',
        message: error instanceof Error ? error.message : String(error)
      })
    })
  }

  // Each distinct color once, since a palette can share one between types
  function swatches(id: GraphPaletteId): string[] {
    return [...new Set(Object.values(GRAPH_PALETTES[id].nodes))]
  }
</script>

{#snippet colorRows(title: string, roles: ColorRoleInfo<GraphColorRole>[])}
  <section>
    <h4>{title}</h4>
    {#each roles as { role, label, tip } (role)}
      <div class="color-row" data-tip={tip} data-tip-title={label}>
        <label>
          <input
            type="color"
            value={appearance.graphColors[role]}
            oninput={(event): void => previewGraphColor(role, event.currentTarget.value)}
            onchange={(event): void => saved(setGraphColor(role, event.currentTarget.value))}
          />
          {label}
        </label>
        {#if appearance.customColors[role]}
          <button
            class="reset"
            aria-label={`Reset ${label}`}
            onclick={(): void => saved(resetGraphColor(role))}
          >
            Reset
          </button>
        {/if}
      </div>
    {/each}
  </section>
{/snippet}

<div class="appearance">
  <section>
    <h4>Theme</h4>
    <div class="themes" role="radiogroup" aria-label="Theme">
      {#each THEMES as { value, label, tip } (value)}
        <label
          class="choice"
          class:active={appearance.themePreference === value}
          data-tip={tip}
          data-tip-title={label}
        >
          <input
            type="radio"
            name="theme"
            {value}
            checked={appearance.themePreference === value}
            onchange={(): void => saved(setThemePreference(value))}
          />
          {label}
        </label>
      {/each}
    </div>
  </section>

  <section>
    <h4>Graph Palette</h4>
    <div class="palettes" role="radiogroup" aria-label="Graph palette">
      {#each GRAPH_PALETTE_IDS as id (id)}
        <label
          class="choice palette"
          class:active={appearance.palette === id}
          data-tip="Sets the colors of nodes and edges. Colors you change below are kept separately for each palette."
          data-tip-title={GRAPH_PALETTES[id].label}
        >
          <input
            type="radio"
            name="palette"
            value={id}
            checked={appearance.palette === id}
            onchange={(): void => saved(setPalette(id))}
          />
          <span>{GRAPH_PALETTES[id].label}</span>
          <span class="swatches">
            {#each swatches(id) as color (color)}
              <span class="swatch" style:background={color}></span>
            {/each}
          </span>
        </label>
      {/each}
    </div>
  </section>

  {@render colorRows('Nodes and Edges', NODE_COLOR_ROLES)}
  {@render colorRows('Highlights', HIGHLIGHT_COLOR_ROLES)}

  <button
    disabled={!hasCustomColors}
    data-tip="Puts back every color you changed in the current palette."
    data-tip-title="Reset All Colors"
    onclick={(): void => saved(resetAllGraphColors())}
  >
    Reset All Colors
  </button>
</div>

<style>
  .appearance {
    height: 100%;
    overflow-y: auto;
    padding: 1rem;
    display: flex;
    flex-direction: column;
    gap: 1.25rem;
  }

  .appearance > * {
    flex-shrink: 0;
  }

  h4 {
    margin: 0 0 0.5rem;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--color-text-secondary);
  }

  .themes {
    display: flex;
    gap: 0.5rem;
  }

  .palettes {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }

  .choice {
    flex: 1;
    padding: 0.4rem 0.6rem;
    font-size: 0.85rem;
    text-align: center;
    background: var(--color-control);
    border: 1px solid var(--color-border);
    border-radius: 0.375rem;
    cursor: pointer;
  }

  .choice:hover {
    background: var(--color-control-hover);
  }

  .choice.active {
    background: var(--color-primary-soft);
    border-color: var(--color-primary);
  }

  .choice:has(:focus-visible) {
    outline: 2px solid var(--color-primary-text);
    outline-offset: 1px;
  }

  /* Hidden but still focusable, so the arrow keys move between choices */
  .choice input {
    position: absolute;
    opacity: 0;
    pointer-events: none;
  }

  .palette {
    display: flex;
    justify-content: space-between;
    align-items: center;
    text-align: left;
  }

  .swatches {
    display: flex;
    gap: 0.2rem;
  }

  .swatch {
    width: 0.8rem;
    height: 0.8rem;
    border-radius: 50%;
    border: 1px solid var(--color-border);
  }

  .color-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    min-height: 2rem;
    font-size: 0.85rem;
  }

  .color-row label {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    cursor: pointer;
  }

  .color-row input {
    width: 2rem;
    height: 1.5rem;
    padding: 0;
    background: none;
    border: none;
    cursor: pointer;
  }

  .reset {
    min-width: 0;
    min-height: 0;
    padding: 0.15rem 0.5rem;
    font-size: 0.75rem;
  }
</style>
