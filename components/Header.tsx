import React from 'react';
import { NavLink } from 'react-router-dom';
import { SOCIAL_LINKS } from '../constants';

const EMAIL = 'rw761@scarletmail.rutgers.edu';

// Small monochrome marks for the four contact links.
const icons: { label: string; href: string; path: React.ReactNode }[] = [
  {
    label: 'Google Scholar',
    href: SOCIAL_LINKS.scholar,
    path: <path d="M12 3 1 9l11 6 9-4.91V17h2V9L12 3zM5 13.18v4L12 21l7-3.82v-4L12 17l-7-3.82z" />,
  },
  {
    label: 'X',
    href: 'https://x.com/RuiWu560670',
    path: <path d="M18.24 2.25h3.31l-7.23 8.26 8.5 11.24h-6.66l-5.21-6.82-5.97 6.82H1.67l7.73-8.84L1.25 2.25h6.83l4.71 6.23 5.45-6.23zm-1.16 17.52h1.83L7.08 4.13H5.12l11.96 15.64z" />,
  },
  {
    label: 'GitHub',
    href: 'https://github.com/RuiWu1123',
    path: <path d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.36-3.88-1.36-.52-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.78 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.41-2.69 5.38-5.25 5.67.41.36.78 1.06.78 2.13v3.16c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5z" />,
  },
  {
    label: 'CV',
    href: '/cv.pdf',
    path: <path d="M6 2h8l6 6v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2zm7 1.5V9h5.5L13 3.5zM8 12.5v1.5h8v-1.5H8zm0 3.5v1.5h8V16H8zm0-7v1.5h3V9H8z" />,
  },
  {
    label: 'Email',
    href: `mailto:${EMAIL}`,
    path: <path d="M3 5h18a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zm9 7.6L4.3 7H4v.3l8 5.8 8-5.8V7h-.3L12 12.6z" />,
  },
];

const bioLink =
  'text-anthropic-accent underline underline-offset-2 decoration-anthropic-accent/40 hover:decoration-anthropic-accent';

const TABS = [
  { to: '/', label: 'Home' },
  { to: '/research', label: 'Research' },
];

/**
 * The part of the site that never changes: contact icons over the photo and its
 * caption on the left, the greeting and a short bio on the right, and under both
 * the menu whose items swap the content below.
 */
const Header: React.FC = () => (
  <header className="pt-10">
    <div className="flex flex-col sm:flex-row gap-x-10 gap-y-6">
      <div className="w-[240px] shrink-0 mx-auto sm:mx-0">
        <div className="h-11 px-1 flex items-center justify-between">
          {icons.map(({ label, href, path }) => (
            <a
              key={label}
              href={href}
              target={href.startsWith('mailto:') ? undefined : '_blank'}
              rel="noreferrer"
              aria-label={label}
              title={label}
              className="text-anthropic-text/80 hover:text-anthropic-accent transition-colors"
            >
              <svg viewBox="0 0 24 24" className="w-[26px] h-[26px]" fill="currentColor" aria-hidden="true">
                {path}
              </svg>
            </a>
          ))}
        </div>
        <img src="/portrait.jpg" alt="Rui Wu with his cat" className="mt-2 w-[240px] h-[240px] rounded-lg object-cover" />
        <p className="mt-2 text-[14px] font-sans italic text-anthropic-text/75 text-center leading-snug">
          Chilling with my girl (the cat).
          <br />
          <span className="text-[12.5px] not-italic text-anthropic-text/55">Photo taken in Dec 2026</span>
        </p>
      </div>

      <div className="min-w-0 flex-1">
        <h1 className="min-h-11 flex items-center text-[28px] sm:text-[32px] font-serif leading-tight text-anthropic-text">
          Hi, I&apos;m Kris (Rui) Wu.
        </h1>
        <p className="mt-3 text-[16.5px] font-sans text-anthropic-text leading-[1.65]">
          I&apos;m a senior undergraduate in the Computer Science Department at Rutgers
          University&ndash;New Brunswick. I&apos;m currently doing research with{' '}
          <a href="https://www.ruixiangtang.net/" target="_blank" rel="noreferrer" className={bioLink}>
            Ruixiang Tang
          </a>
          , and working closely with{' '}
          <a href="https://hwang595.github.io/" target="_blank" rel="noreferrer" className={bioLink}>
            Hongyi Wang
          </a>
          . My research mainly focuses on AI alignment: I study how to read a model&apos;s own
          signals, such as its internal representations and its reasoning, and use them to monitor
          and mitigate unsafe and misaligned behaviors.
        </p>

        <div className="mt-5 rounded-xl border border-anthropic-accent/45 bg-anthropic-tint/70 px-5 py-4 font-sans">
          <p className="text-[19px] font-serif text-anthropic-accent leading-snug">
            Looking for Fall 2027 PhD opportunities
          </p>
          <p className="mt-1.5 text-[15.5px] leading-[1.6] text-anthropic-text">
            I am applying to PhD programs to work on AI alignment and safety. If my work fits your
            group, I would be glad to talk. Here is my{' '}
            <a href="/cv.pdf" target="_blank" rel="noreferrer" className={bioLink}>
              CV
            </a>
            ; my email is <span className="select-all whitespace-nowrap">{EMAIL}</span>.
          </p>
        </div>
      </div>
    </div>

    <nav className="mt-9 flex gap-x-9 border-b border-anthropic-text/15 text-[17px] font-serif">
      {TABS.map(({ to, label }) => (
        <NavLink
          key={to}
          to={to}
          end
          className={({ isActive }) =>
            `-mb-px pb-2 border-b-2 transition-colors ${
              isActive
                ? 'border-anthropic-accent text-anthropic-accent'
                : 'border-transparent text-anthropic-text/65 hover:text-anthropic-text'
            }`
          }
        >
          {label}
        </NavLink>
      ))}
    </nav>
  </header>
);

export default Header;
