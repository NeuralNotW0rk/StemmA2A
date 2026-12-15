import { mount } from 'svelte'

import './assets/main.css'

import App from './App.svelte'
import { loadAppearance } from './utils/appearance.svelte'

await loadAppearance()

const app = mount(App, {
  target: document.getElementById('app')!
})

export default app
