/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        sage: {
          DEFAULT: '#315C4C',
          dark: '#224236',
          light: '#477B68',
        },
        rose: {
          soft: '#F2A7B5',
          deep: '#D97B8E',
        },
        cream: {
          DEFAULT: '#FFF7E8',
          card: '#FFFCF5',
          border: '#E6DEC8',
        },
      },
    },
  },
  plugins: [],
};
