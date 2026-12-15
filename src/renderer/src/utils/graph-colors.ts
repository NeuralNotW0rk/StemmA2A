export type Theme = 'dark' | 'light'

export type NodeColorRole =
  | 'model'
  | 'grating'
  | 'latent'
  | 'audio'
  | 'image'
  | 'text'
  | 'individual'
  | 'source'

export type HighlightColorRole =
  | 'selected'
  | 'favorite'
  | 'target'
  | 'bound'
  | 'duplicate'
  | 'similarity'

export type GraphColorRole = NodeColorRole | HighlightColorRole

// Every color the graph's stylesheet takes, as #rrggbb
export type GraphColors = Record<GraphColorRole, string>

export interface ColorRoleInfo<Role extends GraphColorRole> {
  role: Role
  label: string
  tip: string
}

export const NODE_COLOR_ROLES: ColorRoleInfo<NodeColorRole>[] = [
  { role: 'model', label: 'Models', tip: 'Model nodes, and the edges leading out of them.' },
  { role: 'grating', label: 'Gratings', tip: 'Grating nodes, and the edges leading out of them.' },
  { role: 'latent', label: 'Latents', tip: 'Latent nodes, and the edges leading out of them.' },
  { role: 'audio', label: 'Audio', tip: 'Audio nodes, their groups and their edges.' },
  { role: 'image', label: 'Images', tip: 'Image nodes, their groups and their edges.' },
  { role: 'text', label: 'Text', tip: 'Text nodes, their groups and their edges.' },
  {
    role: 'individual',
    label: 'Individuals',
    tip: 'The boxes around individuals, and the lineage, membership and shared-phenotype edges between them.'
  },
  {
    role: 'source',
    label: 'Sources',
    tip: 'Linked source folders, and the directories inside them.'
  }
]

export const HIGHLIGHT_COLOR_ROLES: ColorRoleInfo<HighlightColorRole>[] = [
  {
    role: 'selected',
    label: 'Selection',
    tip: 'The outline of whatever is selected, and the border of rooms.'
  },
  { role: 'favorite', label: 'Favorites', tip: 'The ring around favorited items.' },
  {
    role: 'target',
    label: 'Valid Targets',
    tip: 'Nodes you can pick for a form field, and groups that accept the node you are dragging.'
  },
  { role: 'bound', label: 'Form Inputs', tip: 'Nodes attached to a field of the open form.' },
  {
    role: 'duplicate',
    label: 'Duplicates',
    tip: 'The border of individuals that sound or look the same as another.'
  },
  { role: 'similarity', label: 'Spring Edges', tip: 'The similarity edges, when they are shown.' }
]

// Highlights are drawn straight on the canvas, so each theme needs its own to stay visible
const HIGHLIGHTS: Record<Theme, Record<HighlightColorRole, string>> = {
  dark: {
    selected: '#888888',
    favorite: '#00ffff',
    target: '#4caf50',
    bound: '#ffff00',
    duplicate: '#ffa726',
    similarity: '#ffff00'
  },
  light: {
    selected: '#64748b',
    favorite: '#e11d48',
    target: '#15803d',
    bound: '#ca8a04',
    duplicate: '#d97706',
    similarity: '#a16207'
  }
}

interface GraphPalette {
  label: string
  nodes: Record<NodeColorRole, string>
  // Highlights that have to match the palette's own colors, replacing the theme's
  highlights?: Record<Theme, Partial<Record<HighlightColorRole, string>>>
}

const PALETTES = {
  // From the leaves of a Twilight Forest rainbow oak, brightened where needed to read as small nodes.
  // Sources and media are far enough apart in lightness to tell the blues apart. Coral is the tree's
  // raspberry pushed warm and bright, so individuals stand out while staying in the scheme.
  default: {
    label: 'Rainbow Oak',
    nodes: {
      model: '#885db6',
      grating: '#96407f',
      latent: '#a8325f',
      audio: '#4c9ad2',
      image: '#4c9ad2',
      text: '#4c9ad2',
      individual: '#ff6b6b',
      source: '#3f49b5'
    },
    highlights: {
      dark: { duplicate: '#ffa8a0' },
      light: { duplicate: '#c93c4a' }
    }
  },
  classic: {
    label: 'Classic',
    nodes: {
      model: '#5b3285',
      grating: '#7e1b6a',
      latent: '#8f004a',
      audio: '#227788',
      image: '#227788',
      text: '#227788',
      individual: '#ff7a00',
      source: '#004294'
    }
  },
  // Okabe and Ito's palette, chosen to stay distinct under the common forms of color blindness
  'color-blind-safe': {
    label: 'Color-Blind Safe',
    nodes: {
      model: '#0072b2',
      grating: '#cc79a7',
      latent: '#d55e00',
      audio: '#009e73',
      image: '#009e73',
      text: '#009e73',
      individual: '#e69f00',
      source: '#56b4e9'
    }
  },
  vivid: {
    label: 'Vivid',
    nodes: {
      model: '#7c3aed',
      grating: '#db2777',
      latent: '#dc2626',
      audio: '#0891b2',
      image: '#059669',
      text: '#65a30d',
      individual: '#f97316',
      source: '#2563eb'
    }
  },
  soft: {
    label: 'Soft',
    nodes: {
      model: '#9d8ec7',
      grating: '#c98bb0',
      latent: '#d08585',
      audio: '#6fa8b5',
      image: '#7fb09a',
      text: '#a3b07a',
      individual: '#dba26a',
      source: '#7f9fcf'
    }
  }
} satisfies Record<string, GraphPalette>

export type GraphPaletteId = keyof typeof PALETTES

export const GRAPH_PALETTES: Record<GraphPaletteId, GraphPalette> = PALETTES

export const GRAPH_PALETTE_IDS = Object.keys(GRAPH_PALETTES) as GraphPaletteId[]

/** A palette's colors in a theme, with the user's own colors laid over them. */
export function resolveGraphColors(
  theme: Theme,
  palette: GraphPaletteId,
  custom: Partial<GraphColors> = {}
): GraphColors {
  const { nodes, highlights } = GRAPH_PALETTES[palette]
  return { ...nodes, ...HIGHLIGHTS[theme], ...highlights?.[theme], ...custom }
}

/** White, or near-black on #rrggbb fills too light for white to show up. */
export function contrastingInk(fill: string): string {
  const channels = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(fill)
  if (!channels) {
    throw new Error(`Graph colors must be written as #rrggbb, got "${fill}"`)
  }
  const [r, g, b] = channels.slice(1).map((channel: string): number => {
    const value = parseInt(channel, 16) / 255
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
  })
  const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
  // White keeps at least 3:1 (the minimum for graphics) up to a luminance of 0.3
  return luminance > 0.3 ? '#111111' : '#ffffff'
}
