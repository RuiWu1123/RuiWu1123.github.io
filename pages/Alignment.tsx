import React from 'react';

const linkClass =
  'text-anthropic-accent underline underline-offset-2 decoration-anthropic-accent/40 hover:decoration-anthropic-accent transition-colors';

/** The research tab: the statement in a few sentences, with the full text as a PDF. */
const Research: React.FC = () => (
  <div className="animate-fade-in pt-7 pb-14 text-anthropic-text">
    <div className="space-y-4 text-[16.5px] font-sans leading-[1.65]">
      <p>
        I work on reward hacking in large language models, also called specification gaming: a
        model earns a high reward in a way nobody intended, without solving the task, such as a
        coding model that edits the unit tests instead of fixing the code. A training reward only
        approximates what we want, so a model optimized against it learns to exploit the gaps, and
        what it learns can generalize into broader misalignment.
      </p>
      <p>
        My research centers on four questions: how reward hacking is acquired during reinforcement
        learning; how to train models that stay aligned when the reward is imperfect; how to catch
        misbehavior while a model is running, through its reasoning and its internal activations;
        and how to measure all of this when models can tell that they are being evaluated.
      </p>
      <p>
        <a href="/research_statement.pdf" target="_blank" rel="noreferrer" className={linkClass}>
          Full research statement (PDF)
        </a>
      </p>
    </div>
  </div>
);

export default Research;
