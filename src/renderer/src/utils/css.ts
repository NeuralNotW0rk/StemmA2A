/**
 * Reads the value of a CSS custom property from the root element.
 * @param propertyName The name of the custom property (e.g., '--color-primary').
 * @returns The computed value of the property.
 */
export function getCssVar(propertyName: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(propertyName).trim()
  if (!value) {
    throw new Error(`CSS variable ${propertyName} is not defined. Is tokens.css loaded?`)
  }
  return value
}
