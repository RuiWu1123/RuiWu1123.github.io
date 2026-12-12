/**
 * Runs after `vite build`: renders the home page to static HTML and places it inside
 * the root element of dist/index.html, so that crawlers and link previews that do not
 * run scripts still see the content. The app replaces it when it starts.
 */
import fs from 'node:fs';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { StaticRouter } from 'react-router-dom/server';
import { Layout } from '../App';
import Home from '../pages/Home';

const html = renderToString(
  <StaticRouter location="/">
    <Layout>
      <Home />
    </Layout>
  </StaticRouter>,
);

const file = 'dist/index.html';
const page = fs.readFileSync(file, 'utf8');
if (!page.includes('<!--prerender-->')) throw new Error('prerender marker not found in dist/index.html');
fs.writeFileSync(file, page.replace('<!--prerender-->', html));
console.log(`prerendered home page into ${file} (${html.length} characters)`);
