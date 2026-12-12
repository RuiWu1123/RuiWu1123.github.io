import React from 'react';

const linkClass =
  'text-anthropic-accent underline underline-offset-2 decoration-anthropic-accent/40 hover:decoration-anthropic-accent transition-colors';

const DIRECTIONS = [
  {
    title: 'Signals as training feedback',
    text: 'Read signals during training and use them to adjust the data, reward or loss. My work so far is in post-training: a shortcut score read from hidden states, folded into the GRPO advantage, cut the reward-hacking rate from 99.9% to 24.9% on Phi-4-mini; a probe showed that models encode outcome risk their outputs do not use; and the model’s own safety reasoning chains served as a training signal. I will continue this and also explore pretraining.',
  },
  {
    title: 'Signals as a training target',
    text: 'Train models so that their reasoning and self-reports better reflect what they actually do. I want to study where the supervision for this training comes from, and how far the monitorability it produces generalizes outside training.',
  },
  {
    title: 'Signals as monitors',
    text: 'Use these signals to detect unsafe and misaligned behaviors during RL rollouts and in deployment. I want to study when monitors built on chain of thought and on representations fail, and how to combine them so that their blind spots cover each other.',
  },
];

/** The research tab: the statement in a few sentences, with the full text as a PDF. */
const Research: React.FC = () => (
  <div className="animate-fade-in pt-7 pb-14 text-anthropic-text">
    <h2 className="text-[20px] font-serif">Reading Misalignment from a Model&rsquo;s Own Signals</h2>
    <div className="mt-3 space-y-4 text-[16.5px] font-sans leading-[1.65]">
      <p>
        Unsafe and misaligned behaviors are learned in training and show in the model&rsquo;s own
        signals: information that comes from the model itself, such as its internal representations
        and its reasoning. I study how to read these signals and use them to detect and mitigate
        such behaviors, in three ways.
      </p>
      <ul className="space-y-3">
        {DIRECTIONS.map((d) => (
          <li key={d.title} className="border-l-2 border-anthropic-accent/50 pl-4">
            <span className="font-serif text-anthropic-accent">{d.title}.</span> {d.text}
          </li>
        ))}
      </ul>
      <p>
        <a href="/research_statement.pdf" target="_blank" rel="noreferrer" className={linkClass}>
          Full research statement (PDF)
        </a>
      </p>
    </div>
  </div>
);

export default Research;
