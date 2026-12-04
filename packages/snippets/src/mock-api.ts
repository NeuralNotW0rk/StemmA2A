type Api = Window['api']

// Stands in for the Electron preload bridge (src/preload/index.ts) inside docs examples.
// Examples get everything they show from their scene through props (graph data, operations),
// so the bridge implements no calls: any call fails loudly, and a component that starts
// depending on one shows up as an error rather than as a silently empty example. Because it
// holds no scene data, one bridge serves every example on a page.
export function createMockApi(): Api {
  return new Proxy({} as Api, {
    get(_target: Api, prop: string | symbol): unknown {
      // Let promise checks and devtools inspection pass without tripping the error below
      if (typeof prop === 'symbol' || prop === 'then' || prop === 'toJSON') return undefined
      return (): Promise<never> =>
        Promise.reject(
          new Error(
            `window.api.${prop} isn't available in docs examples. ` +
              "Examples replay recorded data and can't change it."
          )
        )
    }
  })
}

// Installs the mock bridge once per page; later examples reuse it
export function installMockApi(): void {
  if (!('api' in window) || window.api === undefined) {
    window.api = createMockApi()
  }
}
