// @ts-check
import { defineConfig } from 'astro/config'
import starlight from '@astrojs/starlight'
import { unified } from '@astrojs/markdown-remark'
import svelte from '@astrojs/svelte'
import relativeMarkdownLinks from 'astro-rehype-relative-markdown-links'
import starlightLinksValidator from 'starlight-links-validator'

// Served from the StemmA2A repo's GitHub Pages site, under the neuralnotw0rk.github.io user site
const site = 'https://neuralnotw0rk.github.io'
const base = '/StemmA2A'

export default defineConfig({
  site,
  base,
  trailingSlash: 'always',
  markdown: {
    // Pages link to each other as relative .md files, so they also navigate on GitHub; the rehype
    // plugin rewrites those links to site URLs. Rehype plugins need the unified processor, since
    // Astro 7 defaults to Sätteri.
    processor: unified({
      rehypePlugins: [
        [relativeMarkdownLinks, { collectionBase: false, base, trailingSlash: 'always' }]
      ]
    })
  },
  integrations: [
    starlight({
      title: 'StemmA2A',
      // Fails the build on a broken link or heading anchor
      plugins: [starlightLinksValidator()],
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/NeuralNotW0rk/StemmA2A' }
      ],
      editLink: {
        baseUrl: 'https://github.com/NeuralNotW0rk/StemmA2A/edit/main/site/'
      },
      sidebar: [
        { label: 'Introduction', slug: '' },
        { label: 'Getting started', slug: 'getting-started' },
        { label: 'Core concepts', slug: 'concepts' },
        {
          label: 'User guide',
          items: [
            { slug: 'user-guide/interface' },
            { slug: 'user-guide/workflows' },
            { slug: 'user-guide/operations-reference' }
          ]
        },
        {
          label: 'Developer guide',
          items: [
            { slug: 'developer/architecture' },
            { slug: 'developer/extending' },
            { slug: 'developer/remote-engine' },
            { slug: 'developer/known-issues' }
          ]
        }
      ]
    }),
    // Examples are client:only islands; injected CSS keeps each component's styles with its own
    // code, since emitted CSS from nested components (ParameterGraph) never reached the page
    svelte({ emitCss: false })
  ]
})
