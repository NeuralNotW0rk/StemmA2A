import type { CssStyleDeclaration, NodeSingular, EdgeSingular } from 'cytoscape'
import { getCssVar } from '../../utils/css'
import { contrastingInk, type GraphColors } from '../../utils/graph-colors'
import audioSvg from '../../assets/icons/audio.svg?raw'
import imageSvg from '../../assets/icons/image.svg?raw'
import latentSvg from '../../assets/icons/latent.svg?raw'
import gratingSvg from '../../assets/icons/grating.svg?raw'
import modelSvg from '../../assets/icons/model.svg?raw'
import pathSvg from '../../assets/icons/local_path.svg?raw'
import dnaSvg from '../../assets/icons/dna.svg?raw'
import bundleSvg from '../../assets/icons/bundle.svg?raw'
import textSvg from '../../assets/icons/text.svg?raw'

function extractSvgInner(svgContent: string): string {
  const match = svgContent.match(/<svg[^>]*>([\s\S]*?)<\/svg>/i)
  return match ? match[1].trim() : svgContent
}

// The icon files are drawn in white; ink recolors them to stand out on the node they sit on
function toIconUri(svg: string, ink: string): string {
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg.replaceAll('"white"', `"${ink}"`))}`
}

function createStackedBundleSvg(rawSvg: string): string {
  const inner = extractSvgInner(rawSvg)
  return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <g id="icon">
      ${inner}
    </g>
  </defs>
  <use href="#icon" xlink:href="#icon" transform="translate(7.5, 7.5) scale(0.65) translate(-12, -12)" opacity="0.45" />
  <use href="#icon" xlink:href="#icon" transform="translate(12, 12) scale(0.65) translate(-12, -12)" opacity="0.75" />
  <use href="#icon" xlink:href="#icon" transform="translate(16.5, 16.5) scale(0.65) translate(-12, -12)" opacity="1" />
</svg>`
}

const BUNDLE_STACKED_SVGS: Record<string, string> = {
  individual: createStackedBundleSvg(dnaSvg),
  audio: createStackedBundleSvg(audioSvg),
  image: createStackedBundleSvg(imageSvg),
  text: createStackedBundleSvg(textSvg),
  latent: createStackedBundleSvg(latentSvg),
  grating: createStackedBundleSvg(gratingSvg),
  model: createStackedBundleSvg(modelSvg),
  local_path: createStackedBundleSvg(pathSvg)
}

/**
 * An individual's label: its generated alias ("Gen 2 #3"), falling back to its name. Detailed view adds the
 * name ("large-wasp"), which is what travels with it, e.g. into a baked model's name. Fitness and a
 * phenotype-duplicate badge are appended.
 */
function individualLabel(node: NodeSingular, detailed: boolean): string {
  const name = (node.data('name') || node.data('id')) as string
  const alias = node.data('alias') as string | undefined
  let label = alias || name
  if (detailed && alias && alias !== name) {
    label = `${name}\n[${alias}]`
  }
  const isDuplicate =
    node.data('phenotype_status') === 'duplicate' ||
    node.data('context')?.phenotype_status === 'duplicate'
  if (isDuplicate) label += ' [Duplicate]'
  const fitness = node.data('fitness')
  if (fitness !== undefined && fitness !== null) label += `\n[fit: ${fitness}]`
  return label
}

const TEXT_LABEL_CHARS = 40

// The first line of a generated text, shortened to fit under its node
function textLabelPreview(preview: unknown): string {
  if (typeof preview !== 'string') return ''
  const line = preview.trim().split('\n')[0].trim()
  return line.length > TEXT_LABEL_CHARS ? `${line.slice(0, TEXT_LABEL_CHARS).trimEnd()}…` : line
}

// Phrased to read along the arrow, source -> target
const RELATION_LABELS: Record<string, string> = {
  binds_to: 'binds to',
  parent: 'parent of',
  precursor: 'precursor of',
  shares_phenotype: 'shares phenotype',
  expressed_to: 'expressed as',
  member: 'member of',
  expands: 'contains',
  pivot: 'pivot',
  baked_to: 'baked into'
}

export function edgeRelationLabel(edge: EdgeSingular): string {
  const relation = edge.data('relation') as string | undefined
  if (relation && relation !== 'source') {
    return RELATION_LABELS[relation] ?? relation.replace(/_/g, ' ')
  }
  // 'source' just means "fed the operation that made this", so name the role by what the source is
  const sourceNode = edge.source()
  const sourceType = sourceNode.data('member_type') || sourceNode.data('type')
  switch (sourceType) {
    case 'model':
      return 'generated'
    case 'grating':
      return 'applied'
    default:
      return 'input'
  }
}

/**
 * The graph's stylesheet for a set of node and edge colors. Labels and container fills come from the theme's
 * CSS variables, read when this is called, so call it again when either the colors or the theme change.
 */
export function buildGraphStyle(colors: GraphColors): CssStyleDeclaration[] {
  const labelColor = getCssVar('--graph-label')
  const labelBackground = getCssVar('--graph-label-background')
  const containerColor = getCssVar('--graph-container')

  const iconOn = (svg: string, fill: string): string => toIconUri(svg, contrastingInk(fill))

  // An individual's fill is almost transparent, so its icon sits on the canvas, as labels do
  const individualIcon = toIconUri(dnaSvg, labelColor)

  function getBundleColor(memberType?: string): string {
    switch (memberType) {
      case 'individual':
      case 'audio':
      case 'image':
      case 'text':
      case 'latent':
      case 'grating':
      case 'model':
        return colors[memberType]
      default:
        return colors.source
    }
  }

  function getBundleIcon(memberType?: string): string {
    const svg = (memberType && BUNDLE_STACKED_SVGS[memberType]) || bundleSvg
    return iconOn(svg, getBundleColor(memberType))
  }

  return [
    // General style configuration
    {
      selector: 'node',
      style: {
        color: labelColor,
        'text-valign': 'top',
        'text-halign': 'center',
        'text-wrap': 'wrap',
        'text-margin-y': -6
      }
    },
    {
      selector: 'edge',
      style: {
        color: labelColor,
        'edge-text-rotation': 'autorotate',
        'curve-style': 'straight',
        'target-arrow-shape': 'triangle',
        'z-compound-depth': 'bottom'
      }
    },

    // Artifact-specific style configuration
    {
      selector: 'node[type="model"]',
      style: {
        label: (node: NodeSingular) => node.data('name') || node.data('id'),
        'background-color': colors.model,
        'background-image': iconOn(modelSvg, colors.model),
        'background-fit': 'none',
        'background-clip': 'node',
        'background-width': '75%',
        'background-height': '75%',
        width: 60,
        height: 60
      }
    },
    {
      selector: 'node[type="grating"]',
      style: {
        label: (node: NodeSingular) => node.data('name') || node.data('id'),
        'background-color': colors.grating,
        'background-image': iconOn(gratingSvg, colors.grating),
        'background-fit': 'none',
        'background-clip': 'node',
        'background-width': '75%',
        'background-height': '75%',
        width: 50,
        height: 50
      }
    },
    {
      selector: 'node[type="audio"]',
      style: {
        label: (node: NodeSingular) => {
          const name = node.data('name')
          const alias = node.data('alias')
          const promptTxt = node.data('context') && node.data('context')['prompt']
          const secondary = alias || promptTxt

          return secondary ? secondary : name || node.data('id')
        },
        'background-color': colors.audio,
        'background-image': iconOn(audioSvg, colors.audio),
        'background-fit': 'none',
        'background-clip': 'node',
        'background-width': '75%',
        'background-height': '75%',
        width: 30,
        height: 30
      }
    },
    {
      selector: 'node[type="audio"].detailed',
      style: {
        label: (node: NodeSingular) => {
          const name = node.data('name')
          const alias = node.data('alias')
          const promptTxt = node.data('context') && node.data('context')['prompt']
          const secondary = alias || promptTxt

          if (name && secondary && name !== secondary) {
            return `${name}\n[${secondary}]`
          }
          return name || (secondary ? `[${secondary}]` : node.data('id'))
        }
      }
    },
    {
      selector: 'node[type="audio"][?favorite]',
      style: {
        'border-color': colors.favorite,
        'border-width': 4,
        'border-style': 'solid'
      }
    },
    {
      selector: 'node[type="image"]',
      style: {
        label: (node: NodeSingular) => {
          const name = node.data('name')
          const alias = node.data('alias')
          const promptTxt = node.data('context') && node.data('context')['prompt']
          const secondary = alias || promptTxt

          return secondary ? secondary : name || node.data('id')
        },
        'background-color': colors.image,
        'background-image': iconOn(imageSvg, colors.image),
        'background-fit': 'none',
        'background-clip': 'node',
        'background-width': '75%',
        'background-height': '75%',
        width: 30,
        height: 30
      }
    },
    {
      selector: 'node[type="image"].detailed',
      style: {
        label: (node: NodeSingular) => {
          const name = node.data('name')
          const alias = node.data('alias')
          const promptTxt = node.data('context') && node.data('context')['prompt']
          const secondary = alias || promptTxt

          if (name && secondary && name !== secondary) {
            return `${name}\n[${secondary}]`
          }
          return name || (secondary ? `[${secondary}]` : node.data('id'))
        }
      }
    },
    {
      selector: 'node[type="image"][?favorite]',
      style: {
        'border-color': colors.favorite,
        'border-width': 4,
        'border-style': 'solid'
      }
    },
    {
      // Labelled with the opening of what the model wrote, since many texts share one prompt
      selector: 'node[type="text"]',
      style: {
        label: (node: NodeSingular): string => {
          const alias = node.data('alias')
          const preview = textLabelPreview(node.data('preview'))
          return alias || preview || node.data('name') || node.data('id')
        },
        'background-color': colors.text,
        'background-image': iconOn(textSvg, colors.text),
        'background-fit': 'none',
        'background-clip': 'node',
        'background-width': '75%',
        'background-height': '75%',
        width: 30,
        height: 30
      }
    },
    {
      selector: 'node[type="text"].detailed',
      style: {
        label: (node: NodeSingular): string => {
          const name = node.data('name')
          const secondary = node.data('alias') || textLabelPreview(node.data('preview'))
          if (name && secondary && name !== secondary) {
            return `${name}\n[${secondary}]`
          }
          return name || (secondary ? `[${secondary}]` : node.data('id'))
        }
      }
    },
    {
      selector: 'node[type="text"][?favorite]',
      style: {
        'border-color': colors.favorite,
        'border-width': 4,
        'border-style': 'solid'
      }
    },
    {
      selector: 'node[type="latent"]',
      style: {
        label: (node: NodeSingular) => {
          const context = node.data('context')
          const meta = context && context['inversion_metadata']
          // Only native RF inversion can run unconditionally; older k-diffusion latents recorded the
          // flag's default although they were conditioned on their (possibly empty) prompt
          const isUnconditional =
            meta !== undefined && meta !== null
              ? meta['algorithm'] !== 'euler_ode_inversion' &&
                meta['inversion_unconditional'] === true
              : context && context['inversion_unconditional'] === true
          const promptTxt =
            (context && context['prompt']) || (isUnconditional ? '[unconditional]' : '[empty]')
          const strength = context && context['inversion_strength']
          return `${promptTxt}\nx${strength}`
        },
        'background-color': colors.latent,
        'background-image': iconOn(latentSvg, colors.latent),
        'background-fit': 'none',
        'background-clip': 'node',
        'background-width': '75%',
        'background-height': '75%',
        width: 30,
        height: 30
      }
    },

    // Collection-specific style configuration
    {
      selector: 'node[type="group"]',
      style: {
        label: (node: NodeSingular) => {
          const name = node.data('name')
          const alias = node.data('alias')
          const promptTxt = node.data('context') && node.data('context')['prompt']
          const secondary = alias || promptTxt

          return secondary ? secondary : name || node.data('id')
        },
        'text-valign': 'top',
        'text-margin-y': 0,
        'background-color': containerColor,
        'background-opacity': 0.5,
        'border-width': 2,
        shape: 'rectangle',
        padding: '10px'
      }
    },
    {
      selector: 'node[type="group"].detailed',
      style: {
        label: (node: NodeSingular) => {
          const name = node.data('name')
          const alias = node.data('alias')
          const promptTxt = node.data('context') && node.data('context')['prompt']
          const secondary = alias || promptTxt

          if (name && secondary && name !== secondary) {
            return `${name}\n[${secondary}]`
          }
          return name || (secondary ? `[${secondary}]` : node.data('id'))
        }
      }
    },
    {
      selector: 'node[type="group"][member_type="audio"]',
      style: {
        'border-color': colors.audio
      }
    },
    {
      selector: 'node[type="group"][member_type="image"]',
      style: {
        'border-color': colors.image
      }
    },
    {
      selector: 'node[type="group"][member_type="text"]',
      style: {
        'border-color': colors.text
      }
    },
    {
      selector: 'node[type="group"][member_type="latent"]',
      style: {
        'border-color': colors.latent
      }
    },
    {
      selector: 'node[type="group"][member_type="individual"]',
      style: {
        'border-color': colors.individual
      }
    },
    {
      selector: 'node[type="individual"]',
      style: {
        label: (node: NodeSingular): string => individualLabel(node, false),
        'text-valign': 'top',
        'text-margin-y': -8,
        'border-width': 2,
        'border-color': (node: NodeSingular): string => {
          const isDuplicate =
            node.data('phenotype_status') === 'duplicate' ||
            node.data('context')?.phenotype_status === 'duplicate'
          return isDuplicate ? colors.duplicate : colors.individual
        },
        'border-style': (node: NodeSingular): string => {
          const isDuplicate =
            node.data('phenotype_status') === 'duplicate' ||
            node.data('context')?.phenotype_status === 'duplicate'
          return isDuplicate ? 'dotted' : 'dashed'
        },
        'background-color': colors.individual,
        'background-opacity': 0.08,
        'background-image': (node: NodeSingular): string =>
          (node.isParent && node.isParent()) || node.children().length > 0
            ? 'none'
            : individualIcon,
        'background-fit': 'contain',
        'background-clip': 'node',
        'background-width': '75%',
        'background-height': '75%',
        shape: 'rectangle',
        'compound-sizing-wrt-labels': 'include',
        padding: '12px',
        width: 30,
        height: 30
      }
    },
    {
      selector: 'node[type="individual"].detailed',
      style: {
        label: (node: NodeSingular): string => individualLabel(node, true)
      }
    },
    {
      selector: 'node[type="bundle"]',
      style: {
        label: (node: NodeSingular): string => {
          const name = (node.data('name') || node.data('alias') || node.data('id')) as string
          const fitness = node.data('fitness')
          if (fitness !== undefined && fitness !== null) {
            return `${name}\n[fit: ${fitness}]`
          }
          return name
        },
        'background-color': (node: NodeSingular): string =>
          getBundleColor(node.data('member_type')),
        'background-image': (node: NodeSingular): string => getBundleIcon(node.data('member_type')),
        'background-fit': 'none',
        'background-clip': 'node',
        'background-width': '70%',
        'background-height': '70%',
        'border-width': 3,
        'border-color': (node: NodeSingular): string => getBundleColor(node.data('member_type')),
        width: 40,
        height: 40
      }
    },
    {
      selector: 'node[type="bundle"][member_type="individual"]',
      style: {
        'background-color': colors.individual,
        'background-image': getBundleIcon('individual'),
        'border-color': colors.individual
      }
    },
    {
      selector: 'node[type="bundle"][member_type="audio"]',
      style: {
        'background-color': colors.audio,
        'background-image': getBundleIcon('audio'),
        'border-color': colors.audio
      }
    },
    {
      selector: 'node[type="bundle"][member_type="image"]',
      style: {
        'background-color': colors.image,
        'background-image': getBundleIcon('image'),
        'border-color': colors.image
      }
    },
    {
      selector: 'node[type="bundle"][member_type="text"]',
      style: {
        'background-color': colors.text,
        'background-image': getBundleIcon('text'),
        'border-color': colors.text
      }
    },
    {
      selector: 'node[type="bundle"][member_type="latent"]',
      style: {
        'background-color': colors.latent,
        'background-image': getBundleIcon('latent'),
        'border-color': colors.latent
      }
    },
    {
      selector: 'node[type="bundle"][member_type="grating"]',
      style: {
        'background-color': colors.grating,
        'background-image': getBundleIcon('grating'),
        'border-color': colors.grating
      }
    },
    {
      selector: 'node[type="bundle"][member_type="model"]',
      style: {
        'background-color': colors.model,
        'background-image': getBundleIcon('model'),
        'border-color': colors.model
      }
    },
    {
      selector: 'node.compatible-drop-target',
      style: {
        'border-color': colors.target,
        'border-width': 3,
        'border-style': 'dashed'
      }
    },
    {
      selector: 'node.active-drop-target',
      style: {
        'border-color': colors.target,
        'border-width': 5,
        'border-style': 'solid',
        'background-opacity': 0.8
      }
    },
    {
      selector: 'node[type="local_path"]',
      style: {
        label: (node: NodeSingular) => node.data('name') || node.data('id'),
        'background-color': colors.source,
        'background-image': iconOn(pathSvg, colors.source),
        'background-fit': 'none',
        'background-clip': 'node',
        'background-width': '60%',
        'background-height': '60%',
        width: 60,
        height: 60
      }
    },
    {
      selector: 'node[type="directory"]',
      style: {
        label: 'data(path)',
        'text-valign': 'top',
        'text-margin-y': 0,
        'background-color': containerColor,
        'background-opacity': 0.5,
        'border-color': colors.source,
        'border-width': 2,
        shape: 'rectangle',
        padding: '10px'
      }
    },

    // Rooms: a box holding the members that connect to the surrounding view
    {
      selector: 'node[type="room"]',
      style: {
        label: (node: NodeSingular): string => {
          const name = (node.data('name') || node.data('id')) as string
          const count = node.data('_member_count')
          return typeof count === 'number' ? `${name} · ${count} inside` : name
        },
        'text-valign': 'top',
        'text-margin-y': -4,
        'font-weight': 'bold',
        'background-color': containerColor,
        'background-opacity': 0.25,
        'border-color': colors.selected,
        'border-width': 3,
        'border-style': 'double',
        shape: 'round-rectangle',
        padding: '24px',
        width: 120,
        height: 80
      }
    },
    {
      selector: 'node.doorway',
      style: {
        opacity: 0.4
      }
    },

    // Edge-specific style configuration
    {
      selector: 'edge.hidden',
      style: {
        display: 'none'
      }
    },
    {
      selector: 'edge[type="spring"]',
      style: {
        display: 'none',
        'curve-style': 'haystack'
      }
    },
    {
      selector: 'edge[type="spring"].visible',
      style: {
        display: 'element',
        'line-color': colors.similarity,
        opacity: 'mapData(weight, 0, 1, 0, 1)',
        'curve-style': 'straight', // Changed from haystack to support edge labels
        'source-label': 'data(source_label)',
        'source-text-offset': 20,
        'source-text-rotation': 'autorotate',
        'target-arrow-shape': 'none',
        'font-size': 5,
        'text-background-color': labelBackground,
        'text-background-opacity': 0.8,
        'text-background-padding': 4,
        'text-background-shape': 'roundrectangle'
      }
    },
    {
      selector: 'edge[type="model"]',
      style: {
        'line-color': colors.model,
        'target-arrow-color': colors.model
      }
    },
    {
      selector: 'edge[type="grating"]',
      style: {
        'line-color': colors.grating,
        'target-arrow-color': colors.grating
      }
    },
    {
      selector: 'edge[relation="binds_to"]',
      style: {
        'line-style': 'dashed'
      }
    },
    {
      selector: 'edge[relation="shares_phenotype"]',
      style: {
        'line-color': colors.individual,
        'target-arrow-color': colors.individual,
        'line-style': 'dotted',
        'line-dash-pattern': [4, 4],
        'target-arrow-shape': 'triangle',
        opacity: 0.85
      }
    },
    {
      selector: 'edge[type="audio"]',
      style: {
        'line-color': colors.audio,
        'target-arrow-color': colors.audio
      }
    },
    {
      selector: 'edge[type="image"]',
      style: {
        'line-color': colors.image,
        'target-arrow-color': colors.image
      }
    },
    {
      selector: 'edge[type="text"]',
      style: {
        'line-color': colors.text,
        'target-arrow-color': colors.text
      }
    },
    {
      selector: 'edge[type="latent"]',
      style: {
        'line-color': colors.latent,
        'target-arrow-color': colors.latent
      }
    },
    {
      selector: 'edge[type="local_path"]',
      style: {
        'line-color': colors.source,
        'target-arrow-color': colors.source
      }
    },
    {
      selector: 'edge[type="individual"]',
      style: {
        'line-color': colors.individual,
        'target-arrow-color': colors.individual
      }
    },
    {
      selector: 'edge[type="bundle"]',
      style: {
        'line-color': (edge: EdgeSingular): string => {
          const sourceNode = edge.source()
          return getBundleColor(sourceNode.data('member_type'))
        },
        'target-arrow-color': (edge: EdgeSingular): string => {
          const sourceNode = edge.source()
          return getBundleColor(sourceNode.data('member_type'))
        }
      }
    },
    {
      selector: 'edge[relation="member"]',
      style: {
        'line-color': colors.individual,
        'target-arrow-color': colors.individual,
        'line-style': 'dashed'
      }
    },
    {
      selector: 'edge[relation="expressed_to"]',
      style: {
        'line-color': colors.individual,
        'target-arrow-color': colors.individual,
        'line-style': 'dotted'
      }
    },

    {
      selector: 'edge.relation-labeled',
      style: {
        label: edgeRelationLabel,
        'font-size': 12,
        'text-background-color': labelBackground,
        'text-background-opacity': 0.8,
        'text-background-padding': 2,
        'text-background-shape': 'roundrectangle'
      }
    },

    // Overrides
    {
      selector: 'node.highlighted',
      style: {
        'border-color': colors.target,
        'border-width': 3,
        'border-style': 'dashed'
      }
    },
    {
      selector: 'node.bound',
      style: {
        'border-color': colors.bound,
        'border-width': 4,
        'border-style': 'solid'
      }
    },
    {
      selector: 'node.bound-active',
      style: {
        'border-color': colors.target,
        'border-width': 4,
        'border-style': 'solid'
      }
    },
    {
      selector: '.dimmed, node.dimmed, edge.dimmed, edge[type="spring"].dimmed',
      style: {
        opacity: 0.4
      }
    },
    {
      selector: 'edge.hidden:selected',
      style: {
        display: 'element'
      }
    },
    {
      selector: ':selected',
      style: {
        'border-color': colors.selected,
        'border-width': 4,
        'line-color': colors.selected,
        'target-arrow-color': colors.selected
      }
    }
  ]
}
