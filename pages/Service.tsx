import React from 'react';

const REVIEWING = ['ICLR 2027', 'ResponsibleFM Workshop @ NeurIPS 2025'];

const Service: React.FC = () => (
  <div className="animate-fade-in pt-7 pb-14 text-anthropic-text">
    <h2 className="text-[20px] font-serif">Reviewer</h2>
    <ul className="mt-3 space-y-1.5 text-[16.5px] font-sans list-disc pl-5 marker:text-anthropic-accent">
      {REVIEWING.map((v) => (
        <li key={v}>{v}</li>
      ))}
    </ul>
  </div>
);

export default Service;
