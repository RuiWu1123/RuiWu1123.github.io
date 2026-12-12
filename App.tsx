import React, { Component, ErrorInfo, ReactNode } from 'react';
import { HashRouter, Routes, Route, Navigate } from 'react-router-dom';
import Header from './components/Header';
import Footer from './components/Footer';
import Home from './pages/Home';
import Research from './pages/Alignment';
import Blogs from './pages/Blogs';
import Service from './pages/Service';

const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  return (
    <div className="min-h-screen flex flex-col font-sans text-anthropic-text bg-anthropic-bg selection:bg-anthropic-accent/20">
      <main className="flex-grow w-full max-w-[960px] mx-auto px-6">
        <Header />
        {children}
      </main>
      <Footer />
    </div>
  );
};

// Error Boundary to catch runtime crashes
class ErrorBoundary extends Component<{ children: ReactNode }, { hasError: boolean, error: Error | null }> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error("Uncaught error:", error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-[#F4F3EF] text-[#191919] p-8">
          <div className="max-w-md">
            <h1 className="text-2xl font-serif mb-4">Something went wrong</h1>
            <p className="font-sans mb-4">The application encountered an unexpected error.</p>
            <pre className="bg-gray-200 p-4 rounded text-xs overflow-auto mb-4">
              {this.state.error?.message}
            </pre>
            <button 
              onClick={() => window.location.reload()}
              className="px-4 py-2 bg-[#D97757] text-white rounded hover:opacity-90 transition-opacity"
            >
              Reload Page
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

const App: React.FC = () => {
  return (
    <ErrorBoundary>
      <HashRouter>
        <Layout>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/research" element={<Research />} />
            <Route path="/blogs" element={<Blogs />} />
            <Route path="/service" element={<Service />} />
            {/* The research statement's earlier address. */}
            <Route path="/alignment" element={<Navigate to="/research" replace />} />
            {/* Any other address, including the retired blog pages, lands on home. */}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Layout>
      </HashRouter>
    </ErrorBoundary>
  );
};

export default App;