"use client";

import { useState, useRef, useEffect } from "react";

const API = "http://localhost:8000";

export default function Home() {
  const [session, setSession] = useState(null); // {token, role, collections}
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [loginError, setLoginError] = useState("");

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  async function handleLogin(e) {
    e.preventDefault();
    setLoginError("");
    try {
      const res = await fetch(`${API}/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      if (!res.ok) throw new Error((await res.json()).detail || "Login failed");
      setSession(await res.json());
      setMessages([]);
    } catch (err) {
      setLoginError(err.message);
    }
  }

  async function handleSend(e) {
    e.preventDefault();
    const question = input.trim();
    if (!question || busy) return;
    setInput("");
    setMessages((m) => [...m, { who: "user", text: question }]);
    setBusy(true);
    try {
      const res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, token: session.token }),
      });
      if (!res.ok) throw new Error((await res.json()).detail || "Request failed");
      const data = await res.json();
      const blocked = data.answer.toLowerCase().includes("do not have access");
      setMessages((m) => [...m, { who: "bot", ...data, blocked }]);
    } catch (err) {
      setMessages((m) => [...m, { who: "bot", answer: `Error: ${err.message}`, sources: [], blocked: true }]);
    } finally {
      setBusy(false);
    }
  }

  if (!session) {
    return (
      <div className="login-wrap">
        <form className="login-card" onSubmit={handleLogin}>
          <h1>MediBot</h1>
          <p>MediAssist Health Network — internal assistant</p>
          {loginError && <div className="error">{loginError}</div>}
          <input placeholder="Username" value={username}
                 onChange={(e) => setUsername(e.target.value)} />
          <input placeholder="Password" type="password" value={password}
                 onChange={(e) => setPassword(e.target.value)} />
          <button type="submit">Sign in</button>
          <div className="demo-hint">
            Demo accounts: dr.mehta/doctor · nurse.priya/nurse ·
            billing.ravi/billing_executive · tech.anand/technician · admin.sys/admin
          </div>
        </form>
      </div>
    );
  }

  return (
    <div className="shell">
      <aside className="sidebar">
        <h2>MediBot</h2>
        <div>
          <span className="role-badge">{session.role}</span>
        </div>
        <div>
          <h3>Accessible collections</h3>
          <div style={{ marginTop: ".5rem" }}>
            {session.collections.map((c) => (
              <div key={c} className="collection-item">{c}</div>
            ))}
          </div>
        </div>
        <button className="logout" onClick={() => setSession(null)}>Log out</button>
      </aside>

      <main className="chat-area">
        <div className="messages">
          {messages.map((m, i) =>
            m.who === "user" ? (
              <div key={i} className="msg user"><div className="bubble">{m.text}</div></div>
            ) : (
              <div key={i} className="msg bot">
                <div className={`bubble ${m.blocked ? "blocked" : ""}`}>{m.answer}</div>
                <div className="meta-row">
                  {m.retrieval_type && (
                    <span className={`tag ${m.retrieval_type === "sql_rag" ? "sql" : "hybrid"}`}>
                      {m.retrieval_type === "sql_rag" ? "SQL RAG" : "Hybrid RAG"}
                    </span>
                  )}
                </div>
                {m.sources?.length > 0 && (
                  <ul className="sources">
                    Sources:
                    {m.sources.map((s, j) => (
                      <li key={j}>
                        {s.source_document} — {s.section_title || "untitled section"} ({s.collection})
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )
          )}
          {busy && <div className="thinking">MediBot is thinking…</div>}
          <div ref={bottomRef} />
        </div>

        <form className="composer" onSubmit={handleSend}>
          <input
            placeholder="Ask MediBot…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={busy}
          />
          <button type="submit" disabled={busy || !input.trim()}>Send</button>
        </form>
      </main>
    </div>
  );
}
