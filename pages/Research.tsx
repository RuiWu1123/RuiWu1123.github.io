import React from 'react';

const linkClass =
  'text-anthropic-accent underline underline-offset-2 decoration-anthropic-accent/40 hover:decoration-anthropic-accent transition-colors';

const DIRECTIONS = [
  {
    title: 'Signals as training feedback',
    text: 'Read signals during training and use them to adjust the data, reward or loss of the existing training. In post-training, my work has used such signals as training feedback against reward hacking, used them to diagnose what safety training fails to teach, and used the model’s own reasoning chains as a training signal; I will continue this work and also explore pretraining.',
  },
  {
    title: 'Signals as a training target',
    text: 'Train models so that their reasoning and self-reports better reflect what they actually do. Prior work shows that CoT monitorability can be improved through training and that models can be trained to report their own behavior; next I want to study when a model has privileged access to its own states, how to elicit it, and how to use it for self-report.',
  },
  {
    title: 'Signals as monitors',
    text: 'Use these signals to detect unsafe and misaligned behaviors. My work has already read signals of such behaviors from directions in representations and from probes; next I want to study when such monitors fail and how to combine them.',
  },
];

/** The research tab: the statement's opening and its three directions, with the full text as a PDF. */
const Research: React.FC = () => (
  <div className="animate-fade-in pt-7 pb-14 text-anthropic-text">
    <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
      <h2 className="text-[20px] font-serif">Reading Misalignment from a Model&rsquo;s Own Signals</h2>
      <a href="/research_statement.pdf" target="_blank" rel="noreferrer" className={`text-[15px] font-sans whitespace-nowrap ${linkClass}`}>
        Full statement (PDF)
      </a>
    </div>
    <div className="mt-3 space-y-4 text-[16.5px] font-sans leading-[1.65]">
      <p>
        Unsafe and misaligned behaviors are learned in training and show in the model&rsquo;s own
        signals. I study how to read these signals and use them to detect and mitigate such
        behaviors. By the model&rsquo;s own signals I mean information that comes from the model
        itself, such as its internal representations and its reasoning. I group the uses of such
        signals into three kinds:
      </p>
      <ol className="list-decimal pl-6 space-y-3 marker:text-anthropic-text/70">
        {DIRECTIONS.map((d) => (
          <li key={d.title}>
            <span className="font-bold">{d.title}.</span> {d.text}
          </li>
        ))}
      </ol>
    </div>
  </div>
);

export default Research;
