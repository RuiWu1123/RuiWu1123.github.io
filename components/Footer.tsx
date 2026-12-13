import React from 'react';

const Footer: React.FC = () => {
  return (
    <footer className="w-full py-12 border-t border-anthropic-text/5 mt-auto">
      <div className="max-w-[960px] mx-auto px-6 text-center text-anthropic-text text-sm font-sans">
        <p>© {new Date().getFullYear()} Kris Rui Wu</p>
      </div>
    </footer>
  );
};

export default Footer;