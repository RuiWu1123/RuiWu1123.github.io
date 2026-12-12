import React from 'react';

// Filled in once the two entries are provided.
const SERVICE: { role: string; where: string }[] = [];

const Service: React.FC = () => (
  <div className="animate-fade-in pt-7 pb-14 text-[16.5px] font-sans text-anthropic-text">
    {SERVICE.length === 0 ? (
      <p className="text-anthropic-text/70">[two service entries to be added]</p>
    ) : (
      <ul className="space-y-1.5">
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
