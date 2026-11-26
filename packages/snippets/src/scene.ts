import type cytoscape from 'cytoscape'

export const SCENE_VERSION = 1

// A recorded slice of a StemmA2A project, as written by backend/scripts/export_scene.py
export interface Scene {
  version: typeof SCENE_VERSION
  name: string
  description?: string
  graph: { elements: cytoscape.ElementsDefinition }
  // Operations offered by the context menus, in the shape getOperations returns them
  operations: unknown[]
  // Audio element ID -> clip path, relative to the scene file
  audio: Record<string, string>
}

// A scene whose clip paths have been resolved to absolute URLs
export interface LoadedScene extends Scene {
  audioUrls: Record<string, string>
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function validateScene(raw: unknown, url: string): Scene {
  const fail = (reason: string): never => {
    throw new Error(`Scene at ${url} is invalid: ${reason}`)
  }
  if (!isRecord(raw)) return fail('expected a JSON object')
  if (raw.version !== SCENE_VERSION) {
    return fail(`expected version ${SCENE_VERSION}, got ${String(raw.version)}`)
  }
  if (typeof raw.name !== 'string') return fail('missing "name"')
  const graph = raw.graph
  if (!isRecord(graph) || !isRecord(graph.elements)) return fail('missing "graph.elements"')
  if (!Array.isArray(graph.elements.nodes) || !Array.isArray(graph.elements.edges)) {
    return fail('"graph.elements" needs "nodes" and "edges" arrays')
  }
  if (!Array.isArray(raw.operations)) return fail('missing "operations" array')
  if (!isRecord(raw.audio)) return fail('missing "audio" map')
  for (const [id, path] of Object.entries(raw.audio)) {
    if (typeof path !== 'string') fail(`audio entry "${id}" is not a path`)
  }
  return raw as unknown as Scene
}

export async function loadScene(url: string): Promise<LoadedScene> {
  const response = await fetch(url)
  if (!response.ok) {
    throw new Error(`Failed to fetch scene ${url}: ${response.status} ${response.statusText}`)
  }
  const scene = validateScene(await response.json(), url)
  const base = new URL(url, window.location.href)
  const audioUrls = Object.fromEntries(
    Object.entries(scene.audio).map(([id, path]): [string, string] => [
      id,
      new URL(path, base).href
    ])
  )
  return { ...scene, audioUrls }
}
