import { useMemo, useState } from "react";

const API_BASE = "http://localhost:8000";

export default function App() {
  const sessionId = useMemo(() => {
    try {
      const key = "sales_hybrid_session_id";
      const existing = localStorage.getItem(key);
      if (existing) return existing;
      const created = crypto.randomUUID();
      localStorage.setItem(key, created);
      return created;
    } catch {
      return "default-session";
    }
  }, []);

  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState([]);

  const ask = async (e) => {
    e.preventDefault();
    const q = question.trim();
    if (!q || loading) return;

    setMessages((prev) => [...prev, { role: "user", text: q }]);
    setQuestion("");
    setLoading(true);

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, session_id: sessionId }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Request failed");
      }

      const data = await res.json();
      const sourceLines = [];

      if (data.requires_followup && data.followup_options?.length) {
        sourceLines.push(`Follow-up options: ${data.followup_options.join(", ")}`);
      }

      (data.sources || []).forEach((s) => {
        if (s.mode === "entity_resolution" && Array.isArray(s.resolutions)) {
          s.resolutions.forEach((r) => {
            sourceLines.push(
              `Resolved ${r.original_column}: "${r.input_value}" -> "${r.resolved_value}" (similarity=${r.similarity})`
            );
          });
          if (s.rewritten_question) {
            sourceLines.push(`Rewritten question: ${s.rewritten_question}`);
          }
        } else if (s.mode === "hybrid_embedding_sql") {
          sourceLines.push(`Mode: hybrid_embedding_sql (cache_hit=${s.cache_hit}, match=${s.cache_match_type}, similarity=${s.cache_similarity})`);
          sourceLines.push(`Analyzed rows: ${s.rows_total}, returned: ${s.rows_returned}`);
          sourceLines.push(`SQL: ${s.sql}`);
        } else if (s.mode === "followup_resolution") {
          sourceLines.push(`Resolved follow-up: "${s.original_question}" + "${s.user_reply}" => "${s.resolved_question}"`);
        } else if (s.mode === "rank_followup_resolution") {
          sourceLines.push(`Rank follow-up rewrite: ${s.rewritten_question}`);
          if (s.selected_dimension?.original_column) {
            sourceLines.push(`Selected dimension: ${s.selected_dimension.original_column}`);
          }
        } else if (s.mode === "context_resolution" || s.mode === "implicit_context_resolution") {
          sourceLines.push(`Context mode: ${s.mode}`);
          if (s.rewritten_question) {
            sourceLines.push(`Rewritten question: ${s.rewritten_question}`);
          }
          if (s.used_entity?.original_column && s.used_entity?.resolved_value) {
            sourceLines.push(
              `Using context ${s.used_entity.original_column}: "${s.used_entity.resolved_value}"`
            );
          }
        } else if (s.mode === "clarification" && s.options?.length) {
          sourceLines.push(`Please clarify using one of: ${s.options.join(", ")}`);
        }
      });

      if (data.token_usage) {
        const t = data.token_usage;
        sourceLines.push(
          `Tokens this question - prompt: ${t.request_prompt_tokens}, completion: ${t.request_completion_tokens}, total: ${t.request_total_tokens}`
        );
        sourceLines.push(
          `Token totals - prompt: ${t.cumulative_prompt_tokens}, completion: ${t.cumulative_completion_tokens}, total: ${t.cumulative_total_tokens}`
        );
      }

      const text = sourceLines.length
        ? `${data.answer}\n\nDetails:\n${sourceLines.join("\n")}`
        : data.answer;

      setMessages((prev) => [...prev, { role: "assistant", text }]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: `Error: ${err.message}` },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <div className="hero">
        <h1>Sales Data Hybrid Chatbot</h1>
        <p>Embeddings for schema retrieval + full dataset SQL analysis via Mistral.</p>
      </div>

      <div className="chatbox">
        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">Try: Which category has the highest total profit?</div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role}`}>
              <strong>{m.role === "user" ? "You" : "Bot"}</strong>
              <p>{m.text}</p>
            </div>
          ))}
        </div>

        <form className="inputRow" onSubmit={ask}>
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a sales question..."
          />
          <button type="submit" disabled={loading}>
            {loading ? "Thinking..." : "Send"}
          </button>
        </form>
      </div>
    </div>
  );
}
