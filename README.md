# ruiwu1123.github.io

My personal website. React + Vite, deployed to GitHub Pages by an Action on every push to `main`.

## Layout

- `components/Header.tsx` — the fixed top block: icons, photo, bio, PhD notice, tabs
- `pages/` — the two tabs, Home and Research
- `constants.ts` — the publication list
- `public/` — photo, CV, research statement, fonts
- `scripts/prerender.tsx` — writes the home page into `dist/index.html` after the build

## Local development

```bash
npm install
npm run dev     # http://localhost:3000
```

Before pushing:

```bash
npx tsc --noEmit -p tsconfig.json
npm run build
```

`tsc` is not optional — `vite build` only transpiles and will not catch undefined identifiers.
