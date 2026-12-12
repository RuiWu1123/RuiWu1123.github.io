/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './*.tsx', './components/**/*.tsx', './pages/**/*.tsx', './scripts/**/*.tsx'],
  theme: {
    extend: {
      colors: {
        'anthropic-bg': '#FBF9F5', // Page background: warm off-white
        'anthropic-text': '#191919', // Soft black
        'anthropic-accent': '#B4552D', // One accent, a muted terracotta: links, the active tab, the notice
        'anthropic-tint': '#F4EBE1', // Soft fill behind the notice
        'anthropic-gray': '#191919', // Same ink as body text; tints come from opacity
      },
      fontFamily: {
        // One face everywhere: Computer Modern Concrete, the LaTeX serif. `sans` is kept
        // as a key so font-sans classes resolve to the same face.
        serif: ['"Computer Modern Concrete"', 'Georgia', 'serif'],
        sans: ['"Computer Modern Concrete"', 'Georgia', 'serif'],
      },
      animation: {
        'fade-in': 'fadeIn 0.5s ease-out forwards',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0', transform: 'translateY(10px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
      },
    },
  },
  plugins: [],
};
