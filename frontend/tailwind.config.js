/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      colors: {
        surface: {
          canvas: 'rgb(var(--bg-canvas-rgb) / <alpha-value>)',
          card: 'rgb(var(--bg-surface-rgb) / <alpha-value>)',
          panel: 'rgb(var(--bg-elevated-rgb) / <alpha-value>)',
          elevated: 'rgb(var(--bg-elevated-rgb) / <alpha-value>)',
          input: 'rgb(var(--bg-input-rgb) / <alpha-value>)',
          popover: 'rgb(var(--bg-popover-rgb) / <alpha-value>)',
          border: 'var(--border-hairline)',
          'border-strong': 'var(--border-hover)',
        },
        content: {
          primary: 'rgb(var(--text-primary-rgb) / <alpha-value>)',
          secondary: 'rgb(var(--text-secondary-rgb) / <alpha-value>)',
          muted: 'rgb(var(--text-secondary-rgb) / <alpha-value>)',
          placeholder: 'rgb(var(--input-placeholder-rgb) / <alpha-value>)',
        },
        accent: {
          DEFAULT: 'rgb(var(--accent-rgb) / <alpha-value>)',
          hover: 'rgb(var(--accent-hover-rgb) / <alpha-value>)',
          secondary: 'rgb(var(--accent-secondary-rgb) / <alpha-value>)',
          fg: 'rgb(var(--accent-fg-rgb) / <alpha-value>)',
          text: 'rgb(var(--accent-text-rgb) / <alpha-value>)',
        },
        lab: {
          950: 'rgb(var(--bg-canvas-rgb) / <alpha-value>)',
          900: 'rgb(var(--bg-surface-rgb) / <alpha-value>)',
          850: 'rgb(var(--bg-elevated-rgb) / <alpha-value>)',
          800: 'rgb(var(--bg-elevated-rgb) / <alpha-value>)',
        },
        slate: {
          50: 'rgb(var(--slate-50) / <alpha-value>)',
          100: 'rgb(var(--slate-100) / <alpha-value>)',
          200: 'rgb(var(--slate-200) / <alpha-value>)',
          300: 'rgb(var(--slate-300) / <alpha-value>)',
          400: 'rgb(var(--slate-400) / <alpha-value>)',
          500: 'rgb(var(--slate-500) / <alpha-value>)',
          600: 'rgb(var(--slate-600) / <alpha-value>)',
          700: 'rgb(var(--slate-700) / <alpha-value>)',
          800: 'rgb(var(--slate-800) / <alpha-value>)',
          900: 'rgb(var(--slate-900) / <alpha-value>)',
          950: 'rgb(var(--slate-950) / <alpha-value>)',
        },
      },
    },
  },
  plugins: [],
};
