import React from 'react';
import { PUBLICATIONS } from '../constants';

const linkClass =
  'underline underline-offset-2 decoration-anthropic-text/35 hover:decoration-anthropic-text transition-colors';

const AWARDS = [
  {
    name: 'Paul Robeson Scholar',
    detail: 'Rutgers University, 2026',
    link: 'https://www.cs.rutgers.edu/news-events/highlights/highlight-item/celebrating-excellence-2026-paul-robeson-scholars',
  },
  {
    name: 'Novielli Prize',
    detail: 'Rutgers Department of Computer Science, 2026',
    link: 'https://www.cs.rutgers.edu/news-events/highlights/highlight-item/celebrating-excellence-2026-rutgers-computer-science-department-awards',
  },
];

const SectionTitle: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <h2 className="text-[17px] font-serif text-anthropic-text">{children}</h2>
);

/** The first tab: a notice on the left, selected publications and awards on the right. */
const Home: React.FC = () => (
  <div className="animate-fade-in pt-7 pb-14 flex flex-col sm:flex-row gap-x-10 gap-y-8 text-anthropic-text">
    <aside className="w-full sm:w-[210px] shrink-0">
      <div className="border-[1.5px] border-anthropic-text rounded-md px-4 py-5 font-sans">
        <p className="text-[19px] font-serif leading-snug">Looking for PhD opportunities</p>
        <p className="mt-3 text-[13.5px] leading-relaxed">
          I am applying to PhD programs to work on AI alignment and safety. If my work fits your
          group, I would be glad to talk.
        </p>
        <p className="mt-3 text-[13.5px]">
          <a href="/research_statement.pdf" target="_blank" rel="noreferrer" className={linkClass}>
            Research statement
          </a>
        </p>
      </div>
    </aside>

    <div className="min-w-0 flex-1 space-y-8">
      <section>
        <SectionTitle>Selected Publications</SectionTitle>
        <div className="mt-3 space-y-3.5">
          {PUBLICATIONS.map((pub) => (
            <div key={pub.id}>
              <h3 className="text-[14.5px] font-serif leading-[1.4]">
                <a href={pub.link} target="_blank" rel="noreferrer" className="hover:underline underline-offset-4 decoration-anthropic-text/30">
                  {pub.title}
                </a>
              </h3>
              <p className="text-[12.5px] font-sans leading-[1.5]">
                {pub.authors.map((author, idx) => (
                  <span key={idx} className={author.includes('Rui Wu') ? 'font-bold' : ''}>
                    {author}
                    {idx < pub.authors.length - 1 ? ', ' : ''}
                  </span>
                ))}
              </p>
              <p className="text-[12.5px] font-sans leading-[1.5]">
                <span className="italic">{pub.venue}</span>
                {pub.link && (
                  <>
                    {' · '}
                    <a href={pub.link} target="_blank" rel="noreferrer" className={linkClass}>
                      paper
                    </a>
                  </>
                )}
                {pub.github && (
                  <>
                    {' · '}
                    <a href={pub.github} target="_blank" rel="noreferrer" className={linkClass}>
                      code
                    </a>
                  </>
                )}
              </p>
            </div>
          ))}
        </div>
      </section>

      <section>
        <SectionTitle>Selected Awards</SectionTitle>
        <ul className="mt-3 space-y-1.5 text-[14px] font-sans">
          {AWARDS.map((a) => (
            <li key={a.name}>
              <a href={a.link} target="_blank" rel="noreferrer" className={linkClass}>
                {a.name}
              </a>
              , {a.detail}
            </li>
          ))}
        </ul>
      </section>
    </div>
  </div>
);

export default Home;
