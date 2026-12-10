/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        serif: ["var(--font-serif)", "Georgia", "serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      colors: {
        canvas: "#F6F6F4",
        surface: "#FFFFFF",
        stone: "#FBFBF9",
        ink: {
          DEFAULT: "#0D1117",
          secondary: "#4B5563",
          muted: "#6B7280",
        },
        hairline: {
          DEFAULT: "#E5E7EB",
          strong: "#D1D5DB",
        },
        emeraldDesk: {
          DEFAULT: "#0F766E",
          hover: "#115E59",
          tint: "#F0FDFA",
        },
      },
      boxShadow: {
        card: "0 1px 2px rgba(13, 17, 23, 0.04)",
        elevated: "0 12px 32px -8px rgba(13, 17, 23, 0.12)",
      },
    },
  },
  plugins: [],
};
