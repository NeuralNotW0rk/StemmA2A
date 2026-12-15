import { contextBridge, ipcRenderer } from 'electron'
import { electronAPI } from '@electron-toolkit/preload'

// Custom APIs for renderer
const api = {
  getHealth: (): Promise<any> => ipcRenderer.invoke('getHealth'),
  openProject: (): Promise<string | null> => ipcRenderer.invoke('dialog:openProject'),
  newProject: (defaultPath?: string): Promise<string | null> =>
    ipcRenderer.invoke('dialog:newProject', defaultPath),
  getDefaultProjectLocation: (): Promise<string> => ipcRenderer.invoke('getDefaultProjectLocation'),
  selectDirectory: (): Promise<string | null> => ipcRenderer.invoke('dialog:selectDirectory'),
  selectSavePath: (defaultName?: string): Promise<string | null> =>
    ipcRenderer.invoke('dialog:selectSavePath', defaultName),
  getRecentProjects: (): Promise<string[]> => ipcRenderer.invoke('getRecentProjects'),
  removeRecentProject: (projectPath: string): Promise<void> =>
    ipcRenderer.invoke('removeRecentProject', projectPath),
  getAppearance: (): Promise<unknown> => ipcRenderer.invoke('getAppearance'),
  setAppearance: (appearance: unknown): Promise<void> =>
    ipcRenderer.invoke('setAppearance', appearance),
  addRecentProject: (projectPath: string): Promise<void> =>
    ipcRenderer.invoke('addRecentProject', projectPath),
  loadProject: (projectData: any): Promise<any> => ipcRenderer.invoke('loadProject', projectData),
  createProject: (projectData: any): Promise<any> =>
    ipcRenderer.invoke('createProject', projectData),
  forkProject: (elementIds: string[]): Promise<unknown> =>
    ipcRenderer.invoke('forkProject', elementIds),
  getCleanupPreview: (): Promise<unknown> => ipcRenderer.invoke('getCleanupPreview'),
  quarantineFiles: (paths: string[]): Promise<unknown> =>
    ipcRenderer.invoke('quarantineFiles', paths),
  restoreTrash: (batchId: string): Promise<unknown> => ipcRenderer.invoke('restoreTrash', batchId),
  purgeTrash: (batchId: string): Promise<unknown> => ipcRenderer.invoke('purgeTrash', batchId),
  createRoom: (elementIds: string[]): Promise<unknown> =>
    ipcRenderer.invoke('createRoom', elementIds),
  dissolveRoom: (roomId: string): Promise<unknown> => ipcRenderer.invoke('dissolveRoom', roomId),
  setViewRoom: (roomId: string | null): Promise<unknown> =>
    ipcRenderer.invoke('setViewRoom', roomId),
  getEngine: (check?: boolean): Promise<unknown> => ipcRenderer.invoke('getEngine', check),
  setEngine: (settings: unknown, force?: boolean): Promise<unknown> =>
    ipcRenderer.invoke('setEngine', settings, force),
  restoreEngine: (): Promise<unknown> => ipcRenderer.invoke('restoreEngine'),
  getGraphData: (): Promise<any> => ipcRenderer.invoke('getGraphData'),
  get_generate_form_config: (adapterName: string): Promise<any> =>
    ipcRenderer.invoke('get_generate_form_config', adapterName),
  get_import_form_config: (adapterName: string): Promise<any> =>
    ipcRenderer.invoke('get_import_form_config', adapterName),
  getAdapterConfig: (adapterName: string): Promise<any> =>
    ipcRenderer.invoke('getAdapterConfig', adapterName),
  getAudioFile: (audio_id: string): Promise<string | null> =>
    ipcRenderer.invoke('getAudioFile', audio_id),
  getImageFile: (image_id: string): Promise<string | null> =>
    ipcRenderer.invoke('getImageFile', image_id),
  getTextFile: (text_id: string): Promise<string> => ipcRenderer.invoke('getTextFile', text_id),
  openFile: (options: unknown) => ipcRenderer.invoke('dialog:openFile', options),
  getSharedModels: () => ipcRenderer.invoke('getSharedModels'),
  importModel: (data: unknown) => ipcRenderer.invoke('importModel', data),
  exportAudio: (names: string[], exportDir?: string): Promise<any> =>
    ipcRenderer.invoke('exportAudio', names, exportDir),
  registerGrating: (data: unknown) => ipcRenderer.invoke('registerGrating', data),
  getModelLayers: (modelId: string) => ipcRenderer.invoke('getModelLayers', modelId),
  createGrating: (data: unknown) => ipcRenderer.invoke('createGrating', data),
  startEvolution: (data: unknown) => ipcRenderer.invoke('startEvolution', data),
  expressIndividual: (data: unknown) => ipcRenderer.invoke('expressIndividual', data),
  getOperations: (): Promise<any> => ipcRenderer.invoke('getOperations'),
  executeOperation: (data: unknown): Promise<any> => ipcRenderer.invoke('executeOperation', data),
  getExemplarPresets: (individualIds: string[]): Promise<any> =>
    ipcRenderer.invoke('getExemplarPresets', individualIds),
  removeElement: (elementId: string, keepChildren?: boolean): Promise<any> =>
    ipcRenderer.invoke('removeElement', elementId, keepChildren),
  removeElements: (elementIds: string[], keepChildren?: boolean): Promise<any> =>
    ipcRenderer.invoke('removeElements', elementIds, keepChildren),
  updateLabels: (): Promise<any> => ipcRenderer.invoke('updateLabels'),
  repairEdges: (): Promise<any> => ipcRenderer.invoke('repairEdges'),
  updateEmbeddings: (): Promise<any> => ipcRenderer.invoke('updateEmbeddings'),
  pollJobStatus: (jobId: string): Promise<any> => ipcRenderer.invoke('pollJobStatus', jobId),
  getTransfers: (): Promise<unknown> => ipcRenderer.invoke('getTransfers'),
  groupElements: (memberIds: string[]): Promise<any> =>
    ipcRenderer.invoke('groupElements', memberIds),
  updateGroup: (groupId: string, memberIds: string[]): Promise<any> =>
    ipcRenderer.invoke('updateGroup', groupId, memberIds),
  addExternalSource: (sourcePath: string): Promise<any> =>
    ipcRenderer.invoke('addExternalSource', sourcePath),
  rescanSource: (sourceName: string): Promise<any> =>
    ipcRenderer.invoke('rescanSource', sourceName),
  expandPath: (pathNodeId: string): Promise<any> => ipcRenderer.invoke('expandPath', pathNodeId),
  cancelJob: (jobId: string): Promise<any> => ipcRenderer.invoke('cancel-job', jobId),
  saveNodePositions: (
    projectName: string,
    positions: Record<string, { x: number; y: number }>
  ): Promise<void> => ipcRenderer.invoke('saveNodePositions', projectName, positions),
  updateElement: (elementName: string, attributes: Record<string, any>): Promise<any> =>
    ipcRenderer.invoke('updateElement', elementName, attributes),
  exportSharedModel: (modelId: string): Promise<unknown> =>
    ipcRenderer.invoke('exportSharedModel', modelId)
}

// Use `contextBridge` APIs to expose Electron APIs to
// renderer only if context isolation is enabled, otherwise
// just add to the DOM global.
if (process.contextIsolated) {
  try {
    contextBridge.exposeInMainWorld('electron', electronAPI)
    contextBridge.exposeInMainWorld('api', api)
  } catch (error) {
    console.error(error)
  }
} else {
  // @ts-ignore (define in dts)
  window.electron = electronAPI
  // @ts-ignore (define in dts)
  window.api = api
}
