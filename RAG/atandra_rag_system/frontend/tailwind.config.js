/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        gpt: {
          main: "#ffffff",
          sidebar: "#f9f9f9",
          userBubble: "#f4f4f4",
          border: "#e5e5e5",
          text: "#0d0d0d",
          muted: "#666666",
          primary: "#10a37f",
          primaryHover: "#0e906f"
        }
      },
      boxShadow: {
        'soft': '0 0 transparent, 0 0 transparent, 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03)',
        'up': '0 -4px 6px -1px rgba(0, 0, 0, 0.05)'
      }
    },
  },
  plugins: [],
}
