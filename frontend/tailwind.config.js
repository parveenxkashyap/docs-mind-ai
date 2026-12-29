/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#08090a',
        panel: '#0f1011',
        elevated: '#161718',
        hover: '#1b1c1d',
        active: '#222326',
        hairline: 'rgba(255, 255, 255, 0.07)',
        'hairline-strong': 'rgba(255, 255, 255, 0.12)',
        accent: '#5e6ad2',
        'accent-hover': '#6b77de',
        'accent-muted': 'rgba(94, 106, 210, 0.14)',
        'accent-border': 'rgba(94, 106, 210, 0.40)',
        'ink-primary': '#f7f8f8',
        'ink-secondary': '#8a8f98',
        'ink-tertiary': '#62666d',
        'status-ok': '#3f9b6c',
        'status-warn': '#c48a2d',
        'status-error': '#d15656',
      },
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', '"Segoe UI"', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
    },
  },
  plugins: [],
};
