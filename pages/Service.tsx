import React from 'react';

const SERVICE: { role: string; where: string }[] = [
  { role: 'Reviewer', where: 'International Conference on Learning Representations (ICLR), 2027' },
  { role: 'Reviewer', where: 'NeurIPS Workshop on Responsible Foundation Models (ResponsibleFM), 2025' },
];

const Service: React.FC = () => (
  <div className="animate-fade-in pt-7 pb-14 text-[16.5px] font-sans text-anthropic-text">
    {SERVICE.length === 0 ? (
      <p className="text-anthropic-text/70">[two service entries to be added]</p>
    ) : (
      <ul className="space-y-2">
        {SERVICE.map((s) => (
          <li key={s.role + s.where}>
            {s.role}, {s.where}
          </li>
        ))}
      </ul>
    )}
  </div>
);

export default Service;
