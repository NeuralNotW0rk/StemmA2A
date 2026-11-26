import type { LoadedScene } from './scene'

type Api = Window['api']

// Stands in for the Electron preload bridge (src/preload/index.ts) inside docs examples.
// Only the calls a scene can answer are implemented; any other call fails loudly, so a
// component that starts depending on a new call shows up as an error rather than as a
// silently empty example.
export function createMockApi(scene: LoadedScene): Api {
  const implemented: Partial<Api> = {
    getOperations: async (): Promise<{ success: true; operations: unknown[] }> => ({
      success: true,
      operations: scene.operations
    })
  }

  return new Proxy(implemented, {
    get(target: Partial<Api>, prop: string | symbol): unknown {
      if (typeof prop === 'string' && prop in target) return target[prop as keyof Api]
      // Let promise checks and devtools inspection pass without tripping the error below
      if (typeof prop === 'symbol' || prop === 'then' || prop === 'toJSON') return undefined
      return (): Promise<never> =>
        Promise.reject(
          new Error(
            `window.api.${prop} isn't available in docs examples (scene "${scene.name}"). ` +
              "Examples replay recorded data and can't change it."
          )
        )
    }
  }) as Api
}

// Installs the mock bridge for this page. window.api is a single global, so for now a page can
// show one scene; a second scene is an error rather than a silent swap of the first one's data.
let installedFor: string | null = null

export function installMockApi(scene: LoadedScene): void {
  if (installedFor !== null && installedFor !== scene.name) {
    throw new Error(
      `A mock api for scene "${installedFor}" is already installed; ` +
        `pages can't yet mix scenes ("${scene.name}")`
    )
  }
  window.api = createMockApi(scene)
  installedFor = scene.name
}
