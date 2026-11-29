/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        // Light-mode design system
        brand: {
          DEFAULT: "#2563EB",
          50: "#EFF6FF",
          100: "#DBEAFE",
          600: "#2563EB",
          700: "#1D4ED8",
        },
        surface: {
          DEFAULT: "#FFFFFF",
          subtle: "#F8FAFC",
        },
        border: {
          DEFAULT: "#E2E8F0",
          strong: "#CBD5E1",
        },
        content: {
          heading: "#0F172A",
          body: "#334155",
          muted: "#64748B",
        },
        status: {
          "real-bg": "#ECFDF5",
          "real-border": "#6EE7B7",
          "real-text": "#065F46",
          "real-accent": "#10B981",
          "fake-bg": "#FEF2F2",
          "fake-border": "#FCA5A5",
          "fake-text": "#991B1B",
          "fake-accent": "#EF4444",
          "warn-bg": "#FFFBEB",
          "warn-border": "#FDE68A",
          "warn-text": "#92400E",
          "warn-accent": "#F59E0B",
        },
      },
      fontFamily: {
        sans: ["Inter", "Plus Jakarta Sans", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "Fira Code", "ui-monospace", "monospace"],
      },
      boxShadow: {
        card: "0 1px 3px 0 rgb(0 0 0 / 0.06), 0 1px 2px -1px rgb(0 0 0 / 0.04)",
        "card-hover": "0 4px 12px 0 rgb(0 0 0 / 0.08), 0 2px 4px -2px rgb(0 0 0 / 0.04)",
        focus: "0 0 0 3px rgb(37 99 235 / 0.2)",
      },
      animation: {
        "slide-indeterminate": "slide 1.5s ease-in-out infinite",
        "fade-in": "fadeIn 0.2s ease-out",
        "slide-up": "slideUp 0.3s ease-out",
      },
      keyframes: {
        slide: {
          "0%": { transform: "translateX(-150%)" },
          "50%": { transform: "translateX(100%)" },
          "100%": { transform: "translateX(400%)" },
        },
        fadeIn: {
          "0%": { opacity: "0" },
          "100%": { opacity: "1" },
        },
        slideUp: {
          "0%": { opacity: "0", transform: "translateY(8px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        borderPulse: {
          "0%, 100%": { borderColor: "rgb(37 99 235)" },
          "50%": { borderColor: "rgb(96 165 250)" },
        },
      },
    },
  },
  plugins: [],
};
