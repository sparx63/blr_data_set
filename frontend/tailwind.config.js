/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#f6f4ef",
        ink: "#1c2b24",
        muted: "#5b6b63",
        line: "#d9e0d8",
        forest: "#1f6b4a",
        forestDark: "#164e36",
        known: "#16A34A",
        unknown: "#D97706",
        noise: "#64748B",
        unclear: "#7C3AED",
      },
      fontFamily: {
        sans: ["Source Sans 3", "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"],
        display: ["Source Serif 4", "Georgia", "serif"],
      },
      boxShadow: {
        card: "0 1px 2px rgba(28, 43, 36, 0.06)",
      },
    },
  },
  plugins: [],
};
