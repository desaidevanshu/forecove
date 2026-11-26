/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#F7F6F0", ink: "#171717", yellow: "#F5D547",
        lime: "#B9E769", sky: "#A9D5F5", line: "#171717"
      },
      boxShadow: {
        brutal: "4px 4px 0 #171717",
        "brutal-sm": "2px 2px 0 #171717"
      }
    }
  },
  plugins: []
};
