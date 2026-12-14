<script lang="ts">
  import type { FormConfig, FormField, ModelData, AudioData } from '../utils/forms'
  import { matchesConditions } from '../utils/forms'
  import type { NodeListItem } from '../utils/types'
  import NodeSelector from './NodeSelector.svelte'
  import NodeSelectorList from './NodeSelectorList.svelte'
  import { SvelteSet } from 'svelte/reactivity'
  import { untrack } from 'svelte'

  let {
    config,
    formData = $bindable(),
    isFormValid = $bindable(),
    contextData = null,
    allowSequences = true
  }: {
    config: FormConfig
    formData: Record<string, unknown>
    isFormValid: boolean
    contextData?: Record<string, unknown> | null
    allowSequences?: boolean
  } = $props()

  const batchFields = new SvelteSet<string>()

  function toggleBatchMode(fieldName: string): void {
    if (batchFields.has(fieldName)) {
      batchFields.delete(fieldName)
    } else {
      batchFields.add(fieldName)
    }
  }

  function randomizeField(fieldName: string, type: string): void {
    let randVal: number
    if (type === 'float') {
      randVal = Number(Math.random().toFixed(4))
    } else {
      randVal = Math.floor(Math.random() * 4294967296)
    }

    if (batchFields.has(fieldName)) {
      const current = formData[fieldName]
      if (current !== undefined && current !== null && String(current).trim() !== '') {
        formData[fieldName] = `${current}, ${randVal}`
      } else {
        formData[fieldName] = String(randVal)
      }
    } else {
      formData[fieldName] = randVal
    }
  }

  let lastConfig: FormConfig | null = null

  $effect(() => {
    if (config !== lastConfig) {
      lastConfig = config
      untrack(() => {
        for (const field of config) {
          const f = field as FormField & { randomizable?: boolean }
          if (f.randomizable) {
            const hasContextValue = contextData && contextData[f.name] !== undefined
            if (!hasContextValue) {
              randomizeField(f.name, f.type)
            }
          }
        }
      })
    }
  })

  let lastConfigProcessed: FormConfig | null = null
  let previousConditionValues: Record<string, unknown> = {}

  $effect(() => {
    // Collect all condition target keys from config's conditionalDefaults
    const targetKeys = new Set<string>(
      config.flatMap((field) =>
        (field.conditionalDefaults ?? []).flatMap((condDefault) => Object.keys(condDefault.show_if))
      )
    )

    // Touch condition keys to establish reactive dependencies
    const currentConditionValues: Record<string, unknown> = {}
    for (const key of targetKeys) {
      const val =
        formData[key] !== undefined ? formData[key] : contextData ? contextData[key] : null
      currentConditionValues[key] = val
    }

    // Check if any condition key changed value compared to previousConditionValues
    let conditionsChanged = false
    for (const key of targetKeys) {
      if (currentConditionValues[key] !== previousConditionValues[key]) {
        conditionsChanged = true
        break
      }
    }

    if (config !== lastConfigProcessed) {
      conditionsChanged = true
      lastConfigProcessed = config
    }

    // Update previousConditionValues
    previousConditionValues = currentConditionValues

    // Only apply conditional defaults if conditions changed (or on initial config load)
    if (conditionsChanged) {
      const data = { ...contextData, ...formData }

      untrack(() => {
        for (const field of config) {
          if (field.conditionalDefaults) {
            let matchedDefaultValue: unknown = undefined
            let conditionsMet = false

            for (const condDefault of field.conditionalDefaults) {
              if (matchesConditions(condDefault.show_if, data)) {
                matchedDefaultValue = condDefault.value
                conditionsMet = true
                break
              }
            }

            if (conditionsMet && matchedDefaultValue !== undefined) {
              formData[field.name] = matchedDefaultValue
            } else if (!conditionsMet && field.defaultValue !== undefined) {
              formData[field.name] = field.defaultValue
            }
          }
        }
      })
    }
  })

  $effect(() => {
    isFormValid = visibleFields.every((f) => {
      if (f.type === 'node-list') {
        const items = formData[f.name] as unknown[]
        const minCount = f.minItems ?? (f.validation?.required ? 1 : 0)
        return Array.isArray(items) && items.length >= minCount
      }
      return (
        !f.validation?.required ||
        (formData[f.name] != null &&
          (typeof formData[f.name] !== 'string' || String(formData[f.name]).trim() !== ''))
      )
    })
  })

  export function getPayload(): Record<string, unknown> {
    const payload: Record<string, unknown> = {}
    for (const field of config) {
      const fieldName = field.name
      const value = formData[fieldName]

      if (value !== undefined && value !== null) {
        if (field.type === 'node' && typeof value === 'object' && value && 'id' in value) {
          payload[fieldName] = value.id
        } else if (field.type === 'node-list' && Array.isArray(value)) {
          const withIds = value
            .map((item: NodeListItem) => ({
              id:
                typeof item.node === 'object' && item.node && 'id' in item.node
                  ? item.node.id
                  : item.node,
              strength: item.strength
            }))
            .filter((item) => Boolean(item.id))
          payload[fieldName] = field.itemStrength
            ? withIds.map((item) => ({
                id: item.id,
                strength: Number(item.strength ?? field.itemStrength?.defaultValue ?? 1.0)
              }))
            : withIds.map((item) => item.id)
        } else {
          payload[fieldName] = value
        }
      }
    }
    return payload
  }

  export function getBatchFields(): Set<string> {
    return batchFields
  }

  async function selectFieldFile(
    fieldName: string,
    filters?: { name: string; extensions: string[] }[]
  ): Promise<void> {
    const plainFilters = filters ? JSON.parse(JSON.stringify(filters)) : undefined
    const path = await window.api.openFile({ title: 'Select File', filters: plainFilters })
    if (path) {
      formData[fieldName] = path
    }
  }

  // A select's tip adds the selected option's description on its own line below the field's own
  function fieldTip(field: FormField): string | undefined {
    if (field.type !== 'select') return field.description
    const selected = field.options?.find((option) => option.value === formData[field.name])
    if (!selected?.description) return field.description
    const optionLine = `${selected.label}: ${selected.description}`
    return field.description ? `${field.description}\n${optionLine}` : optionLine
  }

  async function selectFieldDirectory(fieldName: string): Promise<void> {
    const path = await window.api.selectDirectory()
    if (path) {
      formData[fieldName] = path
    }
  }

  const visibleFields = $derived.by(() => {
    // Collect all condition target keys from config's show_if, disable_if and conditionalProps
    const targetKeys = new Set<string>(
      config.flatMap((field) => {
        const condSets = field.show_if
          ? Array.isArray(field.show_if)
            ? field.show_if
            : [field.show_if]
          : []
        const disableConds = field.disable_if
          ? Array.isArray(field.disable_if)
            ? field.disable_if
            : [field.disable_if]
          : []
        const propConds = (field.conditionalProps ?? []).map((p) => p.show_if)
        return [...condSets, ...disableConds, ...propConds].flatMap((condSet) =>
          Object.keys(condSet)
        )
      })
    )

    // Touch condition keys to establish reactive dependencies
    for (const key of targetKeys) {
      void formData[key]
      void contextData?.[key]
    }

    // Combine context and form data, with form data taking precedence.
    const data = { ...contextData, ...formData }

    return config
      .filter((field: FormField) => {
        if (!field.show_if) {
          return true
        }
        if (Array.isArray(field.show_if)) {
          return field.show_if.some((condSet) => matchesConditions(condSet, data))
        }
        return matchesConditions(field.show_if, data)
      })
      .map((field: FormField): FormField => {
        const disableSets = field.disable_if
          ? Array.isArray(field.disable_if)
            ? field.disable_if
            : [field.disable_if]
          : []
        const disabled = disableSets.some((condSet) => matchesConditions(condSet, data))
        const override = field.conditionalProps?.find((p) => matchesConditions(p.show_if, data))
        if (!override) return { ...field, disabled }
        return {
          ...field,
          disabled,
          label: override.label ?? field.label,
          placeholder: override.placeholder ?? field.placeholder,
          description: override.description ?? field.description,
          step: override.step ?? field.step
        }
      })
  })
</script>

<form
  onsubmit={(e: Event) => {
    e.preventDefault()
  }}
>
  {#each visibleFields as field (field.name)}
    {@const isBatch =
      allowSequences && field.allowSequence !== false && batchFields.has(field.name)}
    <!-- Descriptions show in the tip view while the field is hovered or focused -->
    <!-- A disabled fieldset greys out every control in the field, including its action buttons -->
    <fieldset
      class="form-field"
      disabled={field.disabled}
      data-tip={fieldTip(field)}
      data-tip-title={field.label}
    >
      {#if field.type === 'textarea'}
        <label for={field.name}>{field.label}</label>
        <textarea bind:value={formData[field.name]} id={field.name} placeholder={field.placeholder}
        ></textarea>
      {:else if field.type === 'integer'}
        <label for={field.name}>{field.label}</label>
        <div class="input-row">
          {#if isBatch}
            <input
              type="text"
              bind:value={formData[field.name]}
              id={field.name}
              placeholder="e.g. 1, 2, 5..10:2"
            />
          {:else}
            <input
              type="number"
              step="1"
              bind:value={formData[field.name]}
              onchange={(e) => {
                const value = e.currentTarget.value
                if (value) {
                  formData[field.name] = Math.round(Number(value))
                }
              }}
              id={field.name}
              placeholder={field.placeholder}
            />
          {/if}
          <div class="field-actions">
            {#if (field as FormField & { randomizable?: boolean }).randomizable}
              <button
                type="button"
                class="action-btn"
                onclick={(): void => randomizeField(field.name, field.type)}
                data-tip="Randomize value"
                aria-label="Randomize value"
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="2"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                  ><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle
                    cx="8.5"
                    cy="8.5"
                    r="1.5"
                  ></circle><circle cx="15.5" cy="15.5" r="1.5"></circle><circle
                    cx="15.5"
                    cy="8.5"
                    r="1.5"
                  ></circle><circle cx="8.5" cy="15.5" r="1.5"></circle><circle
                    cx="12"
                    cy="12"
                    r="1.5"
                  ></circle></svg
                >
              </button>
            {/if}
            {#if allowSequences && field.allowSequence !== false}
              <button
                type="button"
                class="action-btn"
                onclick={(): void => toggleBatchMode(field.name)}
                data-tip="Toggle sequence mode"
                aria-label="Toggle sequence mode"
              >
                {isBatch ? '−' : '+'}
              </button>
            {/if}
          </div>
        </div>
      {:else if field.type === 'float'}
        <label for={field.name}>{field.label}</label>
        <div class="input-row">
          {#if isBatch}
            <input
              type="text"
              bind:value={formData[field.name]}
              id={field.name}
              placeholder="e.g. -0.5, 1.2, 2.0..3.0:0.5"
            />
          {:else}
            <input
              type="number"
              step={field.step ?? 'any'}
              bind:value={formData[field.name]}
              id={field.name}
              placeholder={field.placeholder}
            />
          {/if}
          <div class="field-actions">
            {#if (field as FormField & { randomizable?: boolean }).randomizable}
              <button
                type="button"
                class="action-btn"
                onclick={(): void => randomizeField(field.name, field.type)}
                data-tip="Randomize value"
                aria-label="Randomize value"
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="2"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                  ><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle
                    cx="8.5"
                    cy="8.5"
                    r="1.5"
                  ></circle><circle cx="15.5" cy="15.5" r="1.5"></circle><circle
                    cx="15.5"
                    cy="8.5"
                    r="1.5"
                  ></circle><circle cx="8.5" cy="15.5" r="1.5"></circle><circle
                    cx="12"
                    cy="12"
                    r="1.5"
                  ></circle></svg
                >
              </button>
            {/if}
            {#if allowSequences && field.allowSequence !== false}
              <button
                type="button"
                class="action-btn"
                onclick={(): void => toggleBatchMode(field.name)}
                data-tip="Toggle sequence mode"
                aria-label="Toggle sequence mode"
              >
                {isBatch ? '−' : '+'}
              </button>
            {/if}
          </div>
        </div>
      {:else if field.type === 'boolean'}
        <label for={field.name}>{field.label}</label>
        <input
          type="checkbox"
          checked={formData[field.name] === 'true' || formData[field.name] === true}
          onchange={(e: Event & { currentTarget: EventTarget & HTMLInputElement }) =>
            (formData[field.name] = e.currentTarget.checked)}
          id={field.name}
        />
      {:else if field.type === 'file'}
        <label for={field.name}>{field.label}</label>
        <div class="path-input">
          <input type="text" bind:value={formData[field.name]} placeholder={field.placeholder} />
          <button onclick={() => selectFieldFile(field.name, field.filters)}>Browse</button>
        </div>
      {:else if field.type === 'directory'}
        <label for={field.name}>{field.label}</label>
        <div class="path-input">
          <input type="text" bind:value={formData[field.name]} placeholder={field.placeholder} />
          <button onclick={() => selectFieldDirectory(field.name)}>Browse</button>
        </div>
      {:else if field.type === 'select' && field.readonly}
        {@const current = field.options?.find((option) => option.value === formData[field.name])}
        <span class="field-label">{field.label}</span>
        <div class="readonly-value">{current ? current.label : String(formData[field.name] ?? '')}</div>
      {:else if field.type === 'select'}
        <label for={field.name}>{field.label}</label>
        <div class="input-row">
          {#if isBatch}
            <input
              type="text"
              bind:value={formData[field.name]}
              id={field.name}
              placeholder="e.g. value1, value2, value3"
            />
          {:else}
            <select bind:value={formData[field.name]} id={field.name}>
              {#each field.options as option (option.value)}
                <option value={option.value} data-tip={option.description} data-tip-title={option.label}
                  >{option.label}</option
                >
              {/each}
            </select>
          {/if}
          <div class="field-actions">
            {#if (field as FormField & { randomizable?: boolean }).randomizable}
              <button
                type="button"
                class="action-btn"
                onclick={(): void => randomizeField(field.name, field.type)}
                data-tip="Randomize value"
                aria-label="Randomize value"
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="2"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                  ><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle
                    cx="8.5"
                    cy="8.5"
                    r="1.5"
                  ></circle><circle cx="15.5" cy="15.5" r="1.5"></circle><circle
                    cx="15.5"
                    cy="8.5"
                    r="1.5"
                  ></circle><circle cx="8.5" cy="15.5" r="1.5"></circle><circle
                    cx="12"
                    cy="12"
                    r="1.5"
                  ></circle></svg
                >
              </button>
            {/if}
            {#if allowSequences && field.allowSequence !== false}
              <button
                type="button"
                class="action-btn"
                onclick={(): void => toggleBatchMode(field.name)}
                data-tip="Toggle sequence mode"
                aria-label="Toggle sequence mode"
              >
                {isBatch ? '−' : '+'}
              </button>
            {/if}
          </div>
        </div>
      {:else if field.type === 'node'}
        <NodeSelector
          label={field.label}
          filter={field.filter}
          bind:node={formData[field.name] as ModelData | AudioData}
          allowBatchToggle={allowSequences && field.allowSequence !== false}
          onBatchToggle={(active: boolean): void => {
            if (active) {
              batchFields.add(field.name)
            } else {
              batchFields.delete(field.name)
            }
          }}
          id={field.name}
        />
      {:else if field.type === 'node-list'}
        <NodeSelectorList
          title={field.label}
          addButtonText={`Add ${field.itemLabel || 'Item'}`}
          filter={field.filter}
          bind:items={formData[field.name] as NodeListItem[]}
          idPrefix={field.name}
          minItems={field.minItems || 0}
          showStrengths={!!field.itemStrength}
          strengthLabel={field.itemStrength?.label}
          strengthTip={field.itemStrength?.description}
          strengthStep={field.itemStrength?.step}
          defaultStrength={field.itemStrength?.defaultValue}
          allowStrengthSequence={false}
        />
      {:else}
        <label for={field.name}>{field.label}</label>
        <div class="input-row">
          {#if isBatch}
            <input
              type="text"
              bind:value={formData[field.name]}
              id={field.name}
              placeholder="e.g. value1, value2, value3"
            />
          {:else}
            <!-- Default to text input for 'string' and others -->
            <input
              type="text"
              bind:value={formData[field.name]}
              id={field.name}
              placeholder={field.placeholder}
            />
          {/if}
          <div class="field-actions">
            {#if (field as FormField & { randomizable?: boolean }).randomizable}
              <button
                type="button"
                class="action-btn"
                onclick={(): void => randomizeField(field.name, field.type)}
                data-tip="Randomize value"
                aria-label="Randomize value"
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="2"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                  ><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle
                    cx="8.5"
                    cy="8.5"
                    r="1.5"
                  ></circle><circle cx="15.5" cy="15.5" r="1.5"></circle><circle
                    cx="15.5"
                    cy="8.5"
                    r="1.5"
                  ></circle><circle cx="8.5" cy="15.5" r="1.5"></circle><circle
                    cx="12"
                    cy="12"
                    r="1.5"
                  ></circle></svg
                >
              </button>
            {/if}
            {#if allowSequences && field.allowSequence !== false}
              <button
                type="button"
                class="action-btn"
                onclick={(): void => toggleBatchMode(field.name)}
                data-tip="Toggle sequence mode"
                aria-label="Toggle sequence mode"
              >
                {isBatch ? '−' : '+'}
              </button>
            {/if}
          </div>
        </div>
      {/if}
    </fieldset>
  {/each}
</form>

<style>
  .form-field {
    /* A fieldset only so a whole field can be disabled; drop its default box */
    min-width: 0;
    margin: 0 0 1rem;
    padding: 0;
    border: 0;
  }

  .form-field:disabled {
    opacity: 0.45;
  }

  .form-field:last-child {
    margin-bottom: 0;
  }

  .input-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }

  .field-actions {
    display: flex;
    gap: 0.5rem;
    align-items: center;
    flex-shrink: 0;
  }

  .action-btn {
    background: none;
    border: 1px solid var(--color-overlay-border-primary);
    color: var(--color-overlay-text);
    cursor: pointer;
    width: 24px;
    height: 24px;
    min-width: 24px;
    min-height: 24px;
    flex: 0 0 24px;
    border-radius: 50%;
    font-size: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0;
    box-sizing: border-box;
  }

  label,
  .field-label {
    display: block;
    font-weight: 500;
    margin-bottom: 0.5rem;
  }

  .readonly-value {
    padding: 0.5rem 0.75rem;
    border: 1px dashed var(--color-border-glass-1);
    border-radius: 0.375rem;
    color: var(--color-text-overlay-secondary);
  }

  .input-row > input[type='text'],
  .input-row > input[type='number'],
  .input-row > select {
    flex: 1;
    min-width: 0;
  }

  input[type='text'],
  input[type='number'],
  textarea,
  select {
    width: 100%;
    background: var(--color-border-glass-1);
    border: 1px solid var(--color-overlay-border-primary);
    color: var(--color-overlay-text);
    padding: 0.5rem;
    border-radius: 0.375rem;
    box-sizing: border-box;
  }

  .path-input {
    display: flex;
    gap: 0.5rem;
  }

  .path-input input {
    flex: 1;
    background: var(--color-border-glass-1);
    border: 1px solid var(--color-overlay-border-primary);
    color: var(--color-overlay-text);
    padding: 0.5rem;
    border-radius: 0.375rem;
  }

  .path-input button {
    background: var(--color-primary-t-30);
    border: 1px solid var(--color-primary-t-50);
    color: var(--color-overlay-text);
    padding: 0.5rem 1rem;
    border-radius: 0.375rem;
    cursor: pointer;
  }
</style>
