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
    label: 'Email',
    href: `mailto:${EMAIL}`,
    path: <path d="M3 5h18a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zm9 7.6L4.3 7H4v.3l8 5.8 8-5.8V7h-.3L12 12.6z" />,
  },
];

const TABS = [
  { to: '/', label: 'Home' },
  { to: '/research', label: 'Research' },
  { to: '/blogs', label: 'Blogs' },
  { to: '/service', label: 'Service' },
];

/**
 * The part of the site that never changes: contact icons over the photo and its
 * caption on the left, the greeting and a short bio on the right, and under both
 * the menu whose items swap the content below.
 */
const Header: React.FC = () => (
  <header className="pt-10">
    <div className="flex flex-col sm:flex-row gap-x-10 gap-y-6">
      <div className="w-[210px] shrink-0 mx-auto sm:mx-0">
        <div className="h-10 flex items-center gap-4">
          {icons.map(({ label, href, path }) => (
            <a
              key={label}
              href={href}
              target={href.startsWith('mailto:') ? undefined : '_blank'}
              rel="noreferrer"
              aria-label={label}
              title={label}
              className="text-anthropic-text/75 hover:text-anthropic-text transition-colors"
            >
              <svg viewBox="0 0 24 24" className="w-[22px] h-[22px]" fill="currentColor" aria-hidden="true">
                {path}
              </svg>
            </a>
          ))}
        </div>
        <img src="/portrait.jpg" alt="Rui Wu" className="mt-2 w-[210px] h-[210px] rounded-md object-cover object-[50%_18%]" />
        <p className="mt-2 text-[13px] font-sans italic text-anthropic-text/75 text-center">By the sea.</p>
      </div>

      <div className="min-w-0 flex-1">
        <h1 className="min-h-10 flex items-center text-[26px] sm:text-[28px] font-serif leading-tight text-anthropic-text">
          Hi, I&apos;m Rui Wu, you can call me Kris.
        </h1>
        <p className="mt-4 text-base font-sans text-anthropic-text leading-relaxed">
          I&apos;m a senior undergraduate in Computer Science at Rutgers University&ndash;New
          Brunswick, working on AI alignment with{' '}
          <a
            href="https://www.ruixiangtang.net/"
            target="_blank"
            rel="noreferrer"
            className="underline underline-offset-2 decoration-anthropic-text/35 hover:decoration-anthropic-text"
          >
            Ruixiang Tang
          </a>
          . I study reward hacking in large language models: how it is acquired during
          reinforcement learning, how to train models that stay aligned when the reward is
          imperfect, and how to monitor and measure it.
        </p>
      </div>
    </div>

    <nav className="mt-8 flex gap-x-8 border-b border-anthropic-text/15 text-[15px] font-serif">
      {TABS.map(({ to, label }) => (
        <NavLink
          key={to}
          to={to}
          end
          className={({ isActive }) =>
            `-mb-px pb-2 border-b-2 transition-colors ${
              isActive
                ? 'border-anthropic-text text-anthropic-text'
                : 'border-transparent text-anthropic-text/60 hover:text-anthropic-text'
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
