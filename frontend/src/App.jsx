import { useEffect, useRef, useState } from "react";

const suggestions = [
  "What is the minimum fixed deposit amount?",
  "What happens if a UPI payment fails after debit?",
  "What are the foreclosure charges for a personal loan?",
  "What documents are accepted for Video KYC?",
];

const shortTitles = {
  "Fixed Deposits & Wealth Products": "Fixed deposits",
  "Payments, UPI & Refund Settlement": "UPI & payments",
  "Credit Cards": "Credit cards",
  "Savings Accounts & Banking Operations": "Savings accounts",
  "Personal Loans": "Personal loans",
  "KYC, Compliance & Security": "KYC & security",
};

function App() {
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [sources, setSources] = useState([]);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const endRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    Promise.all([
      fetch("/api/health").then((response) => response.ok ? response.json() : null),
      fetch("/api/sources").then((response) => response.ok ? response.json() : []),
    ])
      .then(([status, library]) => {
        setHealth(status);
        setSources(library);
      })
      .catch(() => setError("The support service is offline. Start the API and refresh."));
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  async function ask(question) {
    const text = question.trim();
    if (!text || loading) return;
    setError("");
    setDraft("");
    setLoading(true);
    const previousMessages = messages;
    const previous = messages.map(({ role, content }) => ({ role, content }));
    setMessages((items) => [...items, { role: "user", content: text }]);
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history: previous.slice(-8) }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "The answer could not be generated.");
      setMessages((items) => [...items, { role: "assistant", content: data.answer, ...data }]);
    } catch (reason) {
      setError(reason.message || "Something went wrong. Please try again.");
      setMessages(previousMessages);
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  }

  function resetChat() {
    setMessages([]);
    setError("");
    setDraft("");
    inputRef.current?.focus();
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" aria-label="FinBase home">
          <span className="brand-mark">f</span>
          <span className="brand-name">finbase<span className="brand-ai">AI</span></span>
        </a>
        <div className="sidebar-caption">YOUR FINANCIAL COPILOT</div>
        <button className="new-chat" onClick={resetChat}>
          <span className="plus">+</span> New conversation
        </button>
        <div className="side-section">
          <div className="side-label">YOUR KNOWLEDGE BASE</div>
          <div className="library-count">{sources.length || 6} verified documents</div>
          <div className="source-list">
            {sources.map((source) => (
              <div className="source-item" key={source.source}>
                <span className="pdf-icon">PDF</span>
                <span>{shortTitles[source.title] || source.title}</span>
                <span className="source-pages">{source.pages}p</span>
              </div>
            ))}
            {!sources.length && ["Fixed deposits", "UPI & payments", "Credit cards", "Savings accounts", "Personal loans", "KYC & security"].map((item) => (
              <div className="source-item muted" key={item}><span className="pdf-icon">PDF</span>{item}</div>
            ))}
          </div>
        </div>
        <div className="sidebar-bottom">
          <div className="privacy-card">
            <span className="privacy-icon">✳</span>
            <div><strong>Grounded in policy</strong><small>Answers link back to source pages.</small></div>
          </div>
          <div className="profile-row"><span className="profile-avatar">F</span><span>FinBase Support</span><span className="profile-dot" /></div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><span className="crumb-slash">/</span><strong>AI support</strong></div>
          <div className="topbar-right">
            <span className={`service-status ${health?.status === "ready" ? "online" : ""}`}>
              <i />{health?.status === "ready" ? "Knowledge base ready" : health?.status === "needs_index" ? "Index required" : "Connecting"}
            </span>
            <span className="topbar-divider" />
            <span className="secure-label"><span>⌑</span> Secure session</span>
          </div>
        </header>

        <section className={`conversation ${messages.length ? "has-messages" : ""}`}>
          <div className="conversation-inner">
            {!messages.length ? (
              <div className="welcome">
                <div className="welcome-kicker"><span className="sparkle">✳</span> FINBASE CUSTOMER CARE</div>
                <h1>Money questions,<br /><span>answered with clarity.</span></h1>
                <p className="welcome-copy">Ask about your account, payments, loans or cards.<br />Every answer is grounded in FinBase's official policies.</p>
                <div className="prompt-heading"><span>TRY ASKING</span><span className="prompt-line" /></div>
                <div className="suggestion-grid">
                  {suggestions.map((question, index) => (
                    <button className="suggestion" key={question} onClick={() => ask(question)}>
                      <span className={`suggestion-symbol symbol-${index}`}>{["↗", "↔", "⌁", "◇"][index]}</span>
                      <span>{question}</span><span className="suggestion-arrow">↗</span>
                    </button>
                  ))}
                </div>
                <div className="trust-note"><span>✓</span> No guesswork. If it's not in the documents, we'll tell you.</div>
              </div>
            ) : (
              <div className="message-list">
                {messages.map((message, index) => (
                  <article className={`message-row ${message.role}`} key={`${message.role}-${index}`}>
                    {message.role === "assistant" && <div className="assistant-avatar">f</div>}
                    <div className="message-content">
                      {message.role === "assistant" && <div className="assistant-label">FINBASE AI <span>·</span> {message.mode === "gemini" ? "AI response" : message.mode === "abstain" ? "No matching policy" : "Evidence answer"}</div>}
                      <div className="message-bubble">{message.content || message.answer}</div>
                      {message.role === "assistant" && message.citations?.length > 0 && (
                        <div className="citations">
                          <div className="citation-heading"><span>↳</span> SOURCES IN YOUR POLICY LIBRARY <span className="citation-count">{message.citations.length}</span></div>
                          {message.citations.map((citation, citationIndex) => (
                            <details className="citation-card" key={`${citation.source}-${citation.page}-${citationIndex}`}>
                              <summary>
                                <span className="citation-file">PDF</span>
                                <span className="citation-name"><strong>{citation.title}</strong><small>{citation.source} · Page {citation.page}{citation.section ? ` · ${citation.section}` : ""}</small></span>
                                <span className="citation-score">{Math.round(citation.similarity * 100)}% match</span>
                                <span className="citation-chevron">⌄</span>
                              </summary>
                              <p>{citation.excerpt}</p>
                            </details>
                          ))}
                        </div>
                      )}
                    </div>
                    {message.role === "user" && <div className="user-avatar">G</div>}
                  </article>
                ))}
                {loading && <div className="typing-row"><div className="assistant-avatar">f</div><div><div className="assistant-label">FINBASE AI</div><div className="typing-indicator"><i /><i /><i /></div></div></div>}
                <div ref={endRef} />
              </div>
            )}
          </div>
        </section>

        <footer className="composer-area">
          {error && <div className="error-banner" role="alert">{error}</div>}
          <form className="composer" onSubmit={(event) => { event.preventDefault(); ask(draft); }}>
            <textarea
              ref={inputRef}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); ask(draft); } }}
              placeholder="Ask a question about your finances..."
              rows="1"
              maxLength="2000"
              aria-label="Ask FinBase a question"
              disabled={loading}
            />
            <div className="composer-tools">
              <span className="composer-hint">Answers based on official FinBase documents</span>
              <div className="send-area"><span className="key-hint">↵</span><button className="send-button" type="submit" disabled={!draft.trim() || loading} aria-label="Send question">↑</button></div>
            </div>
          </form>
          <div className="disclaimer"><span>◈</span> FinBase AI can make mistakes. Verify important decisions with a FinBase representative.</div>
        </footer>
      </main>
    </div>
  );
}

export default App;
