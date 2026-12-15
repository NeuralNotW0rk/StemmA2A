import {
  GRAPH_PALETTES,
  resolveGraphColors,
  type GraphColorRole,
  type GraphColors,
  type GraphPaletteId,
  type Theme
} from './graph-colors'
import type { Appearance, ThemePreference } from './types'

let saved = $state<Appearance>({ theme: 'dark', palette: 'default', customColors: {} })

// The main process applies the theme choice through nativeTheme, which this query and the CSS both follow
const lightQuery = window.matchMedia('(prefers-color-scheme: light)')
let theme = $state<Theme>(lightQuery.matches ? 'light' : 'dark')
lightQuery.addEventListener('change', (event: MediaQueryListEvent): void => {
  theme = event.matches ? 'light' : 'dark'
})

const graphColors = $derived<GraphColors>(
  resolveGraphColors(theme, saved.palette, saved.customColors[saved.palette])
)

export const appearance = {
  get themePreference(): ThemePreference {
    return saved.theme
  },
  /** The theme on screen: the preference, or the system's when following it. */
  get theme(): Theme {
    return theme
  },
  get palette(): GraphPaletteId {
    return saved.palette
  },
  get graphColors(): GraphColors {
    return graphColors
  },
  /** The colors the user has changed in the current palette. */
  get customColors(): Partial<GraphColors> {
    return saved.customColors[saved.palette] ?? {}
  }
}

/** Reads the saved appearance. Runs before the app mounts, so the first render already uses it. */
export async function loadAppearance(): Promise<void> {
  const stored = await window.api.getAppearance()
  if (!stored) return
  if (!(stored.palette in GRAPH_PALETTES)) {
    throw new Error(`The saved appearance uses an unknown graph palette: "${stored.palette}"`)
  }
  saved = stored
}

async function save(): Promise<void> {
  await window.api.setAppearance($state.snapshot(saved))
}

export async function setThemePreference(preference: ThemePreference): Promise<void> {
  saved.theme = preference
  await save()
}

export async function setPalette(palette: GraphPaletteId): Promise<void> {
  saved.palette = palette
  await save()
}

/** Shows a color on the graph without saving it, for while the user drags around the color picker. */
export function previewGraphColor(role: GraphColorRole, color: string): void {
  saved.customColors[saved.palette] = { ...saved.customColors[saved.palette], [role]: color }
}

export async function setGraphColor(role: GraphColorRole, color: string): Promise<void> {
  previewGraphColor(role, color)
  await save()
}

export async function resetGraphColor(role: GraphColorRole): Promise<void> {
  const remaining = { ...saved.customColors[saved.palette] }
  delete remaining[role]
  saved.customColors[saved.palette] = remaining
  await save()
}

export async function resetAllGraphColors(): Promise<void> {
  delete saved.customColors[saved.palette]
  await save()
}
