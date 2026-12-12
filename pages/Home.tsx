import React from 'react';
import { PUBLICATIONS } from '../constants';

const linkClass =
  'text-anthropic-accent underline underline-offset-2 decoration-anthropic-accent/40 hover:decoration-anthropic-accent transition-colors';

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

const REVIEWING = ['ICLR 2027', 'ResponsibleFM Workshop @ NeurIPS 2025'];

const SectionTitle: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <h2 className="text-[20px] font-serif text-anthropic-text">{children}</h2>
);

/** The first tab: selected publications on the left; awards and service on the right. */
const Home: React.FC = () => (
  <div className="animate-fade-in pt-7 pb-14 flex flex-col md:flex-row gap-x-12 gap-y-9 text-anthropic-text">
    <section className="min-w-0 flex-1">
      <div className="flex items-baseline justify-between gap-4">
        <SectionTitle>Selected Publications</SectionTitle>
        <span className="text-[13px] font-sans text-anthropic-text/65">* equal contribution</span>
      </div>
      <div className="mt-4 space-y-5">
        {PUBLICATIONS.map((pub) => (
          <div key={pub.id}>
            <h3 className="text-[16.5px] font-serif leading-[1.4]">
              <a href={pub.link} target="_blank" rel="noreferrer" className="hover:text-anthropic-accent transition-colors">
                {pub.title}
              </a>
            </h3>
            <p className="mt-0.5 text-[14px] font-sans leading-[1.5] text-anthropic-text/85">
              {pub.authors.map((author, idx) => (
                <React.Fragment key={idx}>
                  <span className={author.includes('Rui Wu') ? 'font-bold text-anthropic-text' : ''}>{author}</span>
                  {idx < pub.authors.length - 1 ? ', ' : ''}
                </React.Fragment>
              ))}
            </p>
            <p className="mt-0.5 text-[14px] font-sans leading-[1.5]">
              <span className="font-bold text-anthropic-accent">{pub.venue}</span>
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

    <section className="w-full md:w-[270px] shrink-0">
      <SectionTitle>Selected Awards</SectionTitle>
      <ul className="mt-4 space-y-4 font-sans">
        {AWARDS.map((a) => (
          <li key={a.name}>
            <a href={a.link} target="_blank" rel="noreferrer" className={`text-[16.5px] font-serif ${linkClass}`}>
              {a.name}
            </a>
            <p className="mt-0.5 text-[14px] leading-[1.5] text-anthropic-text/85">{a.detail}</p>
          </li>
        ))}
      </ul>

      <div className="mt-9">
        <SectionTitle>Service</SectionTitle>
        <p className="mt-4 text-[16.5px] font-serif">Reviewer</p>
        <ul className="mt-1.5 list-disc pl-5 space-y-1 text-[14px] font-sans leading-[1.5] text-anthropic-text/85 marker:text-anthropic-accent">
          {REVIEWING.map((v) => (
            <li key={v}>{v}</li>
          ))}
        </ul>
      </div>
    </section>
  </div>
);

export default Home;
