import { app, shell, BrowserWindow, ipcMain, dialog, nativeTheme, protocol } from 'electron'
import { join, extname, dirname, basename } from 'path'
import { promises as fs } from 'fs'
import { electronApp, optimizer, is } from '@electron-toolkit/utils'
import icon from '../../resources/icon.png?asset'
import Store from 'electron-store'
import { spawn, ChildProcess } from 'child_process'
import readline from 'readline'
import dotenv from 'dotenv'

dotenv.config({ path: join(app.getAppPath(), '.env') })

const RUN_LOCAL_BACKEND = (process.env.RUN_LOCAL_BACKEND || 'true') === 'true'
const BACKEND_URL = process.env.BACKEND_URL || 'http://127.0.0.1:5000'

// Function to wrap fetch and add Cloudflare headers
async function fetchWithAuth(url: string, options: RequestInit = {}): Promise<Response> {
  const headers = {
    ...options.headers,
    'CF-Access-Client-Id': process.env.CF_ACCESS_CLIENT_ID || '',
    'CF-Access-Client-Secret': process.env.CF_ACCESS_CLIENT_SECRET || ''
  }

  return fetch(url, { ...options, headers })
}

// The "error" field of a backend JSON error body, or null if the body has none
function backendErrorMessage(body: string): string | null {
  try {
    const parsed: unknown = JSON.parse(body)
    if (parsed && typeof parsed === 'object' && 'error' in parsed) {
      const { error } = parsed as { error: unknown }
      return typeof error === 'string' && error ? error : null
    }
  } catch {
    // Not JSON, e.g. an HTML error page from a proxy
  }
  return null
}

let pythonBackend: ChildProcess | null = null
const store = new Store()

interface SavedAppearance {
  theme: 'system' | 'dark' | 'light'
  // The graph palette and custom colors, which only the renderer reads
  [key: string]: unknown
}

// Sets prefers-color-scheme for the renderer's CSS, along with the native title bar and dialogs
function applyTheme(appearance: SavedAppearance | null): void {
  nativeTheme.themeSource = appearance?.theme ?? 'dark'
}

// Backend management
function startPythonBackend(): Promise<void> {
  return new Promise((resolve, reject) => {
    // venv layout differs by OS: Scripts/python.exe on Windows, bin/python elsewhere
    const venvPython =
      process.platform === 'win32' ? join('Scripts', 'python.exe') : join('bin', 'python')
    const venvPath = is.dev
      ? join(app.getAppPath(), 'backend', '.venv', venvPython)
      : join(process.resourcesPath, 'backend', '.venv', venvPython)

    const appPyPath = is.dev
      ? join(app.getAppPath(), 'backend', 'app.py')
      : join(process.resourcesPath, 'backend', 'app.py')

    const spawnEnv = { ...process.env }
    if (!is.dev) {
      spawnEnv.DATA_ROOT = app.getPath('userData')
    }

    if (is.dev && process.platform === 'win32') {
      // In dev mode on Windows, open a new terminal that stays open
      console.log('Starting Python backend in new window...')
      const command = ['/c', 'start', 'cmd.exe', '/k', venvPath, '-u', appPyPath]
      pythonBackend = spawn('cmd.exe', command, {
        cwd: join(app.getAppPath(), 'backend'),
        env: spawnEnv
      })

      // Actively poll health endpoint until Python server is ready
      const startTime = Date.now()
      const pollHealth = async (): Promise<void> => {
        try {
          const res = await fetch(`${BACKEND_URL}/health`)
          if (res.ok) {
            console.log('Python backend is ready and responding.')
            resolve()
            return
          }
        } catch (_) {
          // Not ready yet
        }
        if (Date.now() - startTime > 45000) {
          console.warn('Timed out waiting for Python backend to respond to health check.')
          resolve()
          return
        }
        setTimeout(pollHealth, 500)
      }
      setTimeout(pollHealth, 1000)
    } else {
      // For production or other dev platforms
      const cwd = is.dev ? join(app.getAppPath(), 'backend') : undefined
      pythonBackend = spawn(venvPath, ['-u', appPyPath], {
        stdio: ['pipe', 'pipe', 'pipe'], // Use pipes to capture output
        env: spawnEnv,
        cwd
      })

      let backendReady = false
      const handleMessage = (message: string): void => {
        if (!backendReady && message.includes('Running on http://127.0.0.1:5000')) {
          backendReady = true
          console.log('Python backend started')
          resolve()
        }
      }

      const stdoutReader = readline.createInterface({ input: pythonBackend.stdout! })
      stdoutReader.on('line', (line): void => {
        console.log(`Python Backend: ${line}`)
        handleMessage(line)
      })

      const stderrReader = readline.createInterface({ input: pythonBackend.stderr! })
      stderrReader.on('line', (line): void => {
        // Log stderr as regular output, since Flask/Werkzeug logs INFO here
        console.log(`Python Backend: ${line}`)
        handleMessage(line)
      })

      pythonBackend.on('error', (error): void => {
        console.error('Failed to start Python backend:', error)
        reject(error)
      })

      pythonBackend.on('exit', (code): void => {
        console.log(`Python backend exited with code ${code}`)
      })
    }
  })
}

function stopPythonBackend(): void {
  if (pythonBackend) {
    console.log('Stopping Python backend...')
    pythonBackend.kill()
    pythonBackend = null
  }
}

function createWindow(): void {
  // Create the browser window.
  const mainWindow = new BrowserWindow({
    width: 900,
    height: 670,
    show: false,
    autoHideMenuBar: true,
    ...(process.platform === 'linux' ? { icon } : {}),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      sandbox: false,
      webSecurity: true
    }
  })

  mainWindow.setMenu(null)

  mainWindow.on('ready-to-show', (): void => {
    mainWindow.show()
  })

  mainWindow.webContents.setWindowOpenHandler((details) => {
    shell.openExternal(details.url)
    return { action: 'deny' }
  })

  // HMR for renderer base on electron-vite cli.
  // Load the remote URL for development or the local html file for production.
  if (is.dev && process.env['ELECTRON_RENDERER_URL']) {
    mainWindow.loadURL(process.env['ELECTRON_RENDERER_URL'])
  } else {
    mainWindow.loadFile(join(__dirname, '../renderer/index.html'))
  }
}

// This method will be called when Electron has finished
// initialization and is ready to create browser windows.
// Some APIs can only be used after this event occurs.
app.whenReady().then(async (): Promise<void> => {
  // Set app user model id for windows
  electronApp.setAppUserModelId('com.electron')

  applyTheme(store.get('appearance', null) as SavedAppearance | null)

  protocol.registerFileProtocol('audiop', (request, callback) => {
    const url = request.url.substr(9) // strip 'audiop://'
    callback({ path: decodeURIComponent(url) })
  })

  ipcMain.handle('getHealth', async (): Promise<unknown> => {
    try {
      const response = await fetchWithAuth(`${BACKEND_URL}/health`)
      if (!response.ok) {
        const errorBody = await response.text()
        return {
          status: 'unhealthy',
          error: `Failed to get health status. Status: ${response.status}. Error: ${errorBody}`
        }
      }
      return await response.json()
    } catch (error: unknown) {
      return {
        status: 'offline',
        error: error instanceof Error ? error.message : String(error)
      }
    }
  })

  // Picks the parent folder a new project folder will be created inside
  ipcMain.handle('dialog:newProject', async (_event, defaultPath?: string) => {
    const { canceled, filePaths } = await dialog.showOpenDialog({
      title: 'Choose Project Location',
      buttonLabel: 'Select Folder',
      defaultPath: defaultPath || app.getPath('documents'),
      properties: ['openDirectory', 'createDirectory']
    })
    if (canceled) {
      return null
    } else {
      return filePaths[0]
    }
  })

  ipcMain.handle('getDefaultProjectLocation', async () => {
    return store.get('lastProjectLocation', app.getPath('documents')) as string
  })

  ipcMain.handle('dialog:openProject', async () => {
    const { canceled, filePaths } = await dialog.showOpenDialog({
      title: 'Open Project (select graph.json)',
      buttonLabel: 'Open Project',
      properties: ['openFile'],
      filters: [{ name: 'Project Graph', extensions: ['json'] }],
      defaultPath: app.getPath('documents')
    })
    if (canceled) {
      return null
    }
    if (basename(filePaths[0]).toLowerCase() !== 'graph.json') {
      await dialog.showMessageBox({
        type: 'warning',
        title: 'Not a project file',
        message: 'Please select a project graph.json file.'
      })
      return null
    }
    // The project root is the directory containing graph.json
    return dirname(filePaths[0])
  })

  ipcMain.handle('dialog:selectDirectory', async () => {
    const { canceled, filePaths } = await dialog.showOpenDialog({
      title: 'Select Directory',
      properties: ['openDirectory']
    })
    if (canceled) {
      return null
    } else {
      return filePaths[0]
    }
  })

  ipcMain.handle('dialog:selectSavePath', async (_event, defaultName?: string) => {
    const { canceled, filePath } = await dialog.showSaveDialog({
      title: 'Export Audio File',
      defaultPath: defaultName || 'export.wav',
      buttonLabel: 'Export',
      filters: [
        { name: 'Audio Files', extensions: ['wav', 'mp3', 'ogg'] },
        { name: 'All Files', extensions: ['*'] }
      ]
    })
    if (canceled) {
      return null
    } else {
      return filePath
    }
  })

  ipcMain.handle('dialog:openFile', async (_event, options) => {
    const { canceled, filePaths } = await dialog.showOpenDialog({
      title: options?.title || 'Open File',
      properties: ['openFile'],
      filters: options?.filters || []
    })
    if (canceled) {
      return null
    }
    return filePaths[0]
  })

  ipcMain.handle('getSharedModels', async () => {
    const response = await fetchWithAuth(`${BACKEND_URL}/shared_models`)
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(
        `Failed to fetch shared models. Status: ${response.status}. Error: ${errorBody}`
      )
    }
    const data = await response.json()
    return data.shared_models || []
  })

  ipcMain.handle('importModel', async (_event, modelData) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/register_model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(modelData)
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to import model. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('exportSharedModel', async (_event, modelId: string): Promise<unknown> => {
    const response = await fetchWithAuth(`${BACKEND_URL}/export_shared_model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_id: modelId })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(
        `Failed to export shared model. Status: ${response.status}. Error: ${errorBody}`
      )
    }
    return await response.json()
  })

  ipcMain.handle('registerGrating', async (_event, gratingData) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/register_grating`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(gratingData)
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to register grating. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('getModelLayers', async (_event, modelId) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/model/${modelId}/layers`)
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to get model layers. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('createGrating', async (_event, gratingData) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/create_grating`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(gratingData)
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to create grating. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('startEvolution', async (_event, evolutionData) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/scatter_evolution`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(evolutionData)
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to start evolution. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('expressIndividual', async (_event, expressData) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/express_individual`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(expressData)
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(
        `Failed to express individual. Status: ${response.status}. Error: ${errorBody}`
      )
    }
    return await response.json()
  })

  ipcMain.handle('exportAudio', async (_event, names: string[], exportDir?: string) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ names, export_dir: exportDir })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to export audio. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('getOperations', async () => {
    const response = await fetchWithAuth(`${BACKEND_URL}/operations`)
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to get operations. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('executeOperation', async (_event, operationData) => {
    try {
      const response = await fetchWithAuth(`${BACKEND_URL}/execute_operation`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(operationData)
      })
      if (!response.ok) {
        const errorBody = await response.text()
        let parsedError = `Failed to execute operation. Status: ${response.status}. Error: ${errorBody}`
        try {
          const parsed = JSON.parse(errorBody)
          if (parsed.error) {
            parsedError =
              parsed.error + (parsed.traceback ? `\n\nTraceback:\n${parsed.traceback}` : '')
          }
        } catch (_) {}
        throw new Error(parsedError)
      }
      return await response.json()
    } catch (error) {
      console.error('Execution Error:', error)
      throw error
    }
  })

  ipcMain.handle('pollJobStatus', async (_event, jobId) => {
    try {
      const response = await fetchWithAuth(`${BACKEND_URL}/job_status/${jobId}`)
      if (!response.ok && response.status !== 500 && response.status !== 404) {
        const errorBody = await response.text()
        throw new Error(
          `Failed to poll job status. Status: ${response.status}. Error: ${errorBody}`
        )
      }
      return await response.json()
    } catch (error) {
      console.error('Poll Job Status Error:', error)
      throw error
    }
  })

  ipcMain.handle('cancel-job', async (_event, jobId) => {
    try {
      const response = await fetchWithAuth(`${BACKEND_URL}/jobs/${jobId}/cancel`, {
        method: 'POST'
      })
      if (!response.ok) {
        const errorBody = await response.text()
        throw new Error(`Failed to cancel job. Status: ${response.status}. Error: ${errorBody}`)
      }
      return await response.json()
    } catch (error) {
      console.error('Cancel Job Error:', error)
      throw error
    }
  })

  ipcMain.handle('removeElement', async (_event, elementId, keepChildren = false) => {
    const url = new URL(`${BACKEND_URL}/element/${elementId}`)
    if (keepChildren) {
      url.searchParams.append('keep_children', 'true')
    }
    const response = await fetchWithAuth(url.toString(), {
      method: 'DELETE'
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to remove element. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('removeElements', async (_event, elementIds: string[], keepChildren = false) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/elements`, {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ element_ids: elementIds, keep_children: keepChildren })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to remove elements. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('addExternalSource', async (_event, sourcePath) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/add_external_source`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source_path: sourcePath })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(
        `Failed to add external source. Status: ${response.status}. Error: ${errorBody}`
      )
    }
    return await response.json()
  })

  ipcMain.handle('rescanSource', async (_event, sourceName: string) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/rescan_source`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source_name: sourceName })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to rescan source. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('expandPath', async (_event, pathNodeId) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/expand_path`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path_node_id: pathNodeId })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to expand path. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('updateLabels', async () => {
    const response = await fetchWithAuth(`${BACKEND_URL}/update_labels`, {
      method: 'POST'
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to update labels. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('repairEdges', async () => {
    const response = await fetchWithAuth(`${BACKEND_URL}/repair_edges`, {
      method: 'POST'
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to repair edges. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('updateEmbeddings', async () => {
    const response = await fetchWithAuth(`${BACKEND_URL}/update_embeddings`, {
      method: 'POST'
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(
        `Failed to update embeddings. Status: ${response.status}. Error: ${errorBody}`
      )
    }
    return await response.json()
  })

  ipcMain.handle('groupElements', async (_event, memberIds) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/graph/create_group`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ member_ids: memberIds })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to create group. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('updateGroup', async (_event, groupId, memberIds) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/graph/update_group/${groupId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ member_ids: memberIds })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to update group. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  ipcMain.handle('getExemplarPresets', async (_event, individualIds: string[]) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/exemplar_presets`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ individual_ids: individualIds })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(
        `Failed to get exemplar presets. Status: ${response.status}. Error: ${errorBody}`
      )
    }
    return await response.json()
  })

  async function _getAdapterConfig(adapterName: string): Promise<any> {
    try {
      const response = await fetchWithAuth(`${BACKEND_URL}/adapter_config/${adapterName}`)
      if (!response.ok) {
        const errorBody = await response.text()
        throw new Error(
          `Failed to get adapter config. Status: ${response.status}. Error: ${errorBody}`
        )
      }
      return await response.json()
    } catch (error) {
      console.error('Get Adapter Config Error:', error)
      throw error
    }
  }

  // ... inside app.whenReady()
  ipcMain.handle('getAdapterConfig', async (_event, adapterName) => {
    return await _getAdapterConfig(adapterName)
  })

  ipcMain.handle('get_generate_form_config', async (_event, adapterName) => {
    const config = await _getAdapterConfig(adapterName)
    return config.generate
  })

  ipcMain.handle('get_import_form_config', async (_event, adapterName) => {
    const config = await _getAdapterConfig(adapterName)
    return config.import
  })

  ipcMain.handle('getAppearance', (): SavedAppearance | null => {
    return store.get('appearance', null) as SavedAppearance | null
  })

  ipcMain.handle('setAppearance', (_event, appearance: SavedAppearance): void => {
    applyTheme(appearance)
    store.set('appearance', appearance)
  })

  ipcMain.handle('getRecentProjects', async () => {
    return store.get('recentProjects', []) as string[]
  })

  ipcMain.handle('removeRecentProject', async (_event, projectPath) => {
    const recentProjects = (store.get('recentProjects', []) as string[]).filter(
      (p) => p !== projectPath
    )
    store.set('recentProjects', recentProjects)
  })

  ipcMain.handle('addRecentProject', async (_event, projectPath) => {
    const recentProjects = (store.get('recentProjects', []) as string[]).filter(
      (p) => p !== projectPath
    )
    recentProjects.unshift(projectPath)
    store.set('recentProjects', recentProjects.slice(0, 10))
  })

  ipcMain.handle(
    'getAudioFile',
    async (
      _event: unknown,
      audio_id: string
    ): Promise<{ buffer: Buffer; mimeType: string } | null> => {
      try {
        // 1. Get path from Python backend
        const pathResponse = await fetchWithAuth(`${BACKEND_URL}/audio_path/${audio_id}`)
        if (!pathResponse.ok) {
          const errorBody = await pathResponse.text()
          throw new Error(
            `Failed to get audio path from backend. Status: ${pathResponse.status}. Body: ${errorBody}`
          )
        }
        const { path: audioPath } = await pathResponse.json()

        // 2. Read the file into a buffer
        const audioBuffer = await fs.readFile(audioPath)

        // 3. Determine MIME type
        const extension = extname(audioPath).toLowerCase()
        let mimeType = 'audio/wav' // Default
        if (extension === '.mp3') {
          mimeType = 'audio/mpeg'
        } else if (extension === '.ogg') {
          mimeType = 'audio/ogg'
        } else if (extension === '.m4a') {
          mimeType = 'audio/mp4'
        } else if (extension === '.flac') {
          mimeType = 'audio/flac'
        } else if (extension === '.aiff' || extension === '.aif') {
          mimeType = 'audio/aiff'
        }

        // 4. Return buffer and mime type
        return { buffer: audioBuffer, mimeType: mimeType }
      } catch (error: unknown) {
        console.error('Failed to get audio file:', error)
        return null
      }
    }
  )

  ipcMain.handle('getImageFile', async (_event, image_id) => {
    try {
      // 1. Get path from Python backend
      const pathResponse = await fetchWithAuth(`${BACKEND_URL}/image_path/${image_id}`)
      if (!pathResponse.ok) {
        const errorBody = await pathResponse.text()
        throw new Error(
          `Failed to get image path from backend. Status: ${pathResponse.status}. Body: ${errorBody}`
        )
      }
      const { path: imagePath } = await pathResponse.json()

      // 2. Read the file into a buffer
      const imageBuffer = await fs.readFile(imagePath)

      // 3. Determine MIME type
      const extension = extname(imagePath).toLowerCase()
      let mimeType = 'image/png' // Default
      if (extension === '.jpg' || extension === '.jpeg') {
        mimeType = 'image/jpeg'
      } else if (extension === '.webp') {
        mimeType = 'image/webp'
      } else if (extension === '.gif') {
        mimeType = 'image/gif'
      } else if (extension === '.bmp') {
        mimeType = 'image/bmp'
      }

      // 4. Return buffer and mime type
      return { buffer: imageBuffer, mimeType: mimeType }
    } catch (error) {
      console.error('Failed to get image file:', error)
      return null
    }
  })

  // Rejects on failure, so the renderer can show why the text couldn't be read
  ipcMain.handle('getTextFile', async (_event: unknown, text_id: string): Promise<string> => {
    const response = await fetchWithAuth(`${BACKEND_URL}/text_content/${text_id}`)
    const body = (await response.json()) as { text?: string; error?: string }
    if (!response.ok || typeof body.text !== 'string') {
      throw new Error(body.error || `Failed to read text '${text_id}' (status ${response.status}).`)
    }
    return body.text
  })

  ipcMain.handle(
    'loadProject',
    async (_event, projectData: { project_path?: string; project_name?: string }) => {
      // Load project
      const loadResponse = await fetchWithAuth(`${BACKEND_URL}/load_project`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(projectData)
      })

      // Log status
      console.log(`Main Process: /load_project status: ${loadResponse.status}`)
      if (!loadResponse.ok) {
        const errorText = await loadResponse.text()
        console.error(`Main Process: /load_project error data: ${errorText}`)
        throw new Error(
          backendErrorMessage(errorText) ??
            `Failed to load project. Status code: ${loadResponse.status}`
        )
      }
      return await loadResponse.json()
    }
  )

  ipcMain.handle(
    'createProject',
    async (_event, projectData: { project_path?: string; project_name?: string }) => {
      // In local mode, we might still want to create the directory from the electron app
      if (projectData.project_path) {
        const graphFile = join(projectData.project_path, 'graph.json')
        const exists = await fs
          .access(graphFile)
          .then(() => true)
          .catch(() => false)
        if (exists) {
          throw new Error(
            `A project already exists at ${projectData.project_path}. Use Open Project instead.`
          )
        }
        await fs.mkdir(projectData.project_path, { recursive: true })
        store.set('lastProjectLocation', dirname(projectData.project_path))
      }

      const payload: { project_path?: string; project_name?: string } = { ...projectData }
      if (!payload.project_name && payload.project_path) {
        payload.project_name = payload.project_path.split(/[/\\]/).pop()
      }

      // Create project
      const createResponse = await fetchWithAuth(`${BACKEND_URL}/create_project`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(payload)
      })

      // Log status
      console.log(`Main Process: /create_project status: ${createResponse.status}`)
      if (!createResponse.ok) {
        const errorText = await createResponse.text()
        console.error(`Main Process: /create_project error data: ${errorText}`)
        throw new Error(
          backendErrorMessage(errorText) ??
            `Failed to create project. Status code: ${createResponse.status}`
        )
      }
    }
  )

  const postJson = async (path: string, body: unknown, action: string): Promise<unknown> => {
    const response = await fetchWithAuth(`${BACKEND_URL}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    })
    const result = await response.json()
    if (!response.ok) {
      throw new Error(result.error || `${action} failed. Status: ${response.status}`)
    }
    return result
  }

  ipcMain.handle('forkProject', async (_event, elementIds: string[]) =>
    postJson('/fork_project', { element_ids: elementIds }, 'Fork to project')
  )

  ipcMain.handle('getCleanupPreview', async () => {
    const response = await fetchWithAuth(`${BACKEND_URL}/cleanup`)
    const result = await response.json()
    if (!response.ok) {
      throw new Error(result.error || `Scanning project files failed. Status: ${response.status}`)
    }
    return result
  })

  ipcMain.handle('quarantineFiles', async (_event, paths: string[]) =>
    postJson('/cleanup/quarantine', { paths }, 'Moving files to trash')
  )

  ipcMain.handle('restoreTrash', async (_event, batchId: string) =>
    postJson('/cleanup/restore', { batch_id: batchId }, 'Restoring files')
  )

  ipcMain.handle('purgeTrash', async (_event, batchId: string) =>
    postJson('/cleanup/purge', { batch_id: batchId }, 'Deleting trash')
  )

  ipcMain.handle('createRoom', async (_event, elementIds: string[]) =>
    postJson('/rooms', { element_ids: elementIds }, 'Break out')
  )

  ipcMain.handle('dissolveRoom', async (_event, roomId: string) =>
    postJson(`/rooms/${encodeURIComponent(roomId)}/dissolve`, {}, 'Rejoin')
  )

  ipcMain.handle('setViewRoom', async (_event, roomId: string | null) =>
    postJson('/rooms/view', { room_id: roomId }, 'Changing room')
  )

  ipcMain.handle('getTransfers', async () => {
    const response = await fetchWithAuth(`${BACKEND_URL}/transfers`)
    if (!response.ok) {
      throw new Error(`Getting transfers failed. Status: ${response.status}`)
    }
    return await response.json()
  })

  // With check set, the backend also probes the remote engine service for the connection indicator
  ipcMain.handle('getEngine', async (_event, check = false) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/engine${check ? '?check=1' : ''}`)
    const result = await response.json()
    if (!response.ok) {
      throw new Error(result.error || `Getting engine failed. Status: ${response.status}`)
    }
    return result
  })

  // Returns the backend's reply rather than throwing on 409, so the renderer can offer to abandon
  // unfinished jobs. A successful choice is saved and reapplied whenever the backend starts.
  const setEngine = async (
    settings: { mode: 'local' | 'remote'; remote_url?: string },
    force = false
  ): Promise<unknown> => {
    const response = await fetchWithAuth(`${BACKEND_URL}/engine`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...settings, force })
    })
    const result = await response.json()
    if (response.status === 409) {
      return { conflict: true, ...result }
    }
    if (!response.ok) {
      throw new Error(result.error || `Switching engine failed. Status: ${response.status}`)
    }
    store.set('engine', { mode: result.mode, remote_url: result.remote_url })
    return result
  }

  ipcMain.handle(
    'setEngine',
    async (_event, settings: { mode: 'local' | 'remote'; remote_url?: string }, force = false) =>
      setEngine(settings, force)
  )

  ipcMain.handle('restoreEngine', async () => {
    const saved = store.get('engine') as { mode: 'local' | 'remote'; remote_url?: string } | undefined
    if (!saved) return null
    return setEngine(saved)
  })

  ipcMain.handle('getGraphData', async () => {
    const endpoint = '/graph'
    console.log(`Main Process: getting ${endpoint}`)
    const graphResponse = await fetchWithAuth(`${BACKEND_URL}${endpoint}`)
    console.log(`Main Process: ${endpoint} status: ${graphResponse.status}`)
    if (!graphResponse.ok) {
      const errorText = await graphResponse.text()
      throw new Error(
        `Failed to get graph data from ${endpoint}. Status code: ${graphResponse.status}. Body: ${errorText}`
      )
    }

    const graphDataText = await graphResponse.text()
    console.log(`Main Process: ${endpoint} data received, parsing...`)
    try {
      const parsedData = JSON.parse(graphDataText)
      console.log(`Main Process: ${endpoint} data parsed successfully.`)
      return parsedData.graph_data
    } catch (e) {
      console.error(`Main Process: ${endpoint} JSON parse error:`, e)
      console.error('Main Process: Raw data was:', graphDataText)
      throw new Error('Failed to parse graph data from backend.')
    }
  })

  ipcMain.handle('saveNodePositions', async (_event, projectName, positions) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/save_node_positions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_name: projectName, positions })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(
        `Failed to save node positions. Status: ${response.status}. Error: ${errorBody}`
      )
    }
    return await response.json()
  })

  ipcMain.handle('updateElement', async (_event, elementName, attributes) => {
    const response = await fetchWithAuth(`${BACKEND_URL}/update_element`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: elementName, attributes })
    })
    if (!response.ok) {
      const errorBody = await response.text()
      throw new Error(`Failed to update element. Status: ${response.status}. Error: ${errorBody}`)
    }
    return await response.json()
  })

  // Default open or close DevTools by F12 in development
  // and ignore CommandOrControl + R in production.
  // see https://github.com/alex8088/electron-toolkit/tree/master/packages/utils
  app.on('browser-window-created', (_, window) => {
    optimizer.watchWindowShortcuts(window)
  })

  try {
    if (RUN_LOCAL_BACKEND) {
      await startPythonBackend()
    } else {
      console.log('Skipping local backend start. Assuming backend is running remotely.')
    }
    createWindow()
  } catch (error) {
    console.error('Failed to start application:', error)
    dialog.showErrorBox(
      'Startup Error',
      'Failed to start the Python backend. The application will close.'
    )
    app.quit()
  }

  app.on('activate', function () {
    // On macOS it's common to re-create a window in the app when the
    // dock icon is clicked and there are no other windows open.
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

// Quit when all windows are closed, except on macOS. There, it's common
// for applications and their menu bar to stay active until the user quits
// explicitly with Cmd + Q.
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})

app.on('before-quit', () => {
  stopPythonBackend()
})

// In this file you can include the rest of your app's specific main process
// code. You can also put them in separate files and require them here.
