import { useEffect, useMemo, useState } from 'react'
import { askQuestion, getConversation, getHealth, getHistory } from './api.js'

const citationPattern = /\[PMID:\s*(\d+)\]/g

function renderCitedText(text) {
  const parts = []
  let cursor = 0
  for (const match of text.matchAll(citationPattern)) {
    if (match.index > cursor) parts.push(text.slice(cursor, match.index))
    parts.push(
      <a
        className="inline-citation"
        href={`https://pubmed.ncbi.nlm.nih.gov/${match[1]}/`}
        key={`${match.index}-${match[1]}`}
        rel="noreferrer"
        target="_blank"
      >
        PMID {match[1]}
      </a>,
    )
    cursor = match.index + match[0].length
  }
  if (cursor < text.length) parts.push(text.slice(cursor))
  return parts
}

function Icon({ name, size = 18 }) {
  const common = { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', 'aria-hidden': true }
  if (name === 'spark') return <svg {...common}><path d="m12 2 1.8 7.2L21 11l-7.2 1.8L12 20l-1.8-7.2L3 11l7.2-1.8L12 2Z" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round"/><path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15Z" fill="currentColor"/></svg>
  if (name === 'plus') return <svg {...common}><path d="M12 5v14M5 12h14" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"/></svg>
  if (name === 'search') return <svg {...common}><circle cx="10.8" cy="10.8" r="6.8" stroke="currentColor" strokeWidth="1.7"/><path d="m16 16 4.2 4.2" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round"/></svg>
  if (name === 'arrow') return <svg {...common}><path d="M5 12h14m-6-6 6 6-6 6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"/></svg>
  if (name === 'chevron') return <svg {...common}><path d="m7 9 5 5 5-5" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"/></svg>
  if (name === 'clock') return <svg {...common}><circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="1.6"/><path d="M12 7v5l3.2 2" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round"/></svg>
  if (name === 'book') return <svg {...common}><path d="M5 4.5A2.5 2.5 0 0 1 7.5 2H20v17H7.5A2.5 2.5 0 0 0 5 21.5v-17Z" stroke="currentColor" strokeWidth="1.5"/><path d="M5 18.5A2.5 2.5 0 0 1 7.5 16H20M9 6h7M9 9h7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/></svg>
  return null
}

function EvidenceCard({ item, index }) {
  const [expanded, setExpanded] = useState(false)
  const title = item.title || 'Untitled PubMed record'
  const context = item.study_context || {}
  const contextFields = ['population', 'intervention', 'comparator', 'outcomes', 'study_design']
  const contextItems = contextFields.flatMap((field) => (context[field] || []).map((value) => ({ field, value })))
  return (
    <article className="evidence-card">
      <button className="evidence-summary" onClick={() => setExpanded((value) => !value)} type="button">
        <span className="evidence-rank">{String(index + 1).padStart(2, '0')}</span>
        <span className="evidence-main">
          <span className="evidence-title">{title}</span>
          <span className="evidence-meta">
            <span>PMID {item.pmid}</span>
            {item.publication_year && <span>{item.publication_year}</span>}
            {item.journal && <span>{item.journal}</span>}
          </span>
        </span>
        <span className="evidence-section">{item.section || 'Abstract'}</span>
        <span className={`expand-mark ${expanded ? 'is-expanded' : ''}`}><Icon name="chevron" size={17} /></span>
      </button>
      {expanded && (
        <div className="evidence-detail">
          <p className="passage-text">{item.text}</p>
          <div className="citation-links">
            <a href={`https://pubmed.ncbi.nlm.nih.gov/${item.pmid}/`} rel="noreferrer" target="_blank">Open PubMed <Icon name="arrow" size={13} /></a>
            {item.pmcid && <a href={`https://pmc.ncbi.nlm.nih.gov/articles/${item.pmcid}/`} rel="noreferrer" target="_blank">{item.pmcid} <Icon name="arrow" size={13} /></a>}
            {item.doi && <a href={`https://doi.org/${item.doi}`} rel="noreferrer" target="_blank">DOI <Icon name="arrow" size={13} /></a>}
          </div>
          {item.claim_categories?.length > 0 && (
            <div className="detail-block">
              <span className="detail-label">Evidence categories</span>
              <div className="tag-row">{item.claim_categories.map((category) => <span className="tag" key={category}>{category.replaceAll('_', ' ')}</span>)}</div>
            </div>
          )}
          {contextItems.length > 0 && (
            <div className="detail-block">
              <span className="detail-label">Study context · quote checked</span>
              <div className="context-grid">{contextItems.map(({ field, value }) => <div className="context-item" key={`${field}-${value}`}><span>{field.replaceAll('_', ' ')}</span><strong>{value}</strong></div>)}</div>
            </div>
          )}
        </div>
      )}
    </article>
  )
}

function ConflictCard({ item }) {
  return (
    <article className="conflict-card">
      <div className="conflict-heading"><span className="status-dot conflict-dot" />Potential conflicting findings <span className="review-badge">Review suggested</span></div>
      <div className="conflict-sources">
        {[['a', item.pmid_a, item.title_a, item.text_a], ['b', item.pmid_b, item.title_b, item.text_b]].map(([key, pmid, title, text]) => (
          <div className="conflict-source" key={key}>
            <a href={`https://pubmed.ncbi.nlm.nih.gov/${pmid}/`} rel="noreferrer" target="_blank">PMID {pmid} <Icon name="arrow" size={12} /></a>
            <strong>{title}</strong>
            <p>{text}</p>
          </div>
        ))}
      </div>
    </article>
  )
}

function App() {
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState(null)
  const [sessions, setSessions] = useState([])
  const [conversationId, setConversationId] = useState(null)
  const [health, setHealth] = useState(null)
  const [activeTab, setActiveTab] = useState('supporting')
  const [loading, setLoading] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(true)
  const [error, setError] = useState('')

  const reloadHistory = async () => {
    try {
      const result = await getHistory()
      setSessions(result.sessions || [])
    } catch {
      setSessions([])
    } finally {
      setHistoryLoading(false)
    }
  }

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null))
    reloadHistory()
  }, [])

  const visibleEvidence = useMemo(() => {
    if (!answer) return []
    if (activeTab === 'supporting') return answer.supporting_evidence || []
    if (activeTab === 'inconclusive') return answer.inconclusive_evidence || []
    return answer.conflicting_evidence || []
  }, [answer, activeTab])

  const submitQuestion = async (value = question) => {
    const trimmed = value.trim()
    if (!trimmed || loading) return
    setLoading(true)
    setError('')
    setAnswer(null)
    try {
      const result = await askQuestion({ question: trimmed, top_k: 4, conversation_id: conversationId })
      setAnswer(result)
      setConversationId(result.conversation_id)
      setActiveTab((result.supporting_evidence || []).length ? 'supporting' : 'inconclusive')
      setQuestion('')
      // Show the answer as soon as it arrives. History refresh is secondary and
      // must not keep the results hidden behind the loading state.
      void reloadHistory()
    } catch (requestError) {
      setError(requestError.message || 'The research request failed. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  const startNewResearch = () => {
    setConversationId(null)
    setAnswer(null)
    setQuestion('')
    setError('')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const openConversation = async (id) => {
    setHistoryLoading(true)
    setError('')
    try {
      const transcript = await getConversation(id)
      const lastTurn = transcript.turns?.at(-1)
      setConversationId(id)
      setAnswer(lastTurn?.response || null)
      setQuestion('')
      setActiveTab('supporting')
    } catch (requestError) {
      setError(requestError.message || 'Could not load this research history.')
    } finally {
      setHistoryLoading(false)
    }
  }

  const tabs = [
    { id: 'supporting', label: 'Supporting', count: answer?.supporting_evidence?.length || 0 },
    { id: 'conflicting', label: 'Potential conflicts', count: answer?.conflicting_evidence?.length || 0 },
    { id: 'inconclusive', label: 'Inconclusive', count: answer?.inconclusive_evidence?.length || 0 },
  ]

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark"><Icon name="spark" size={23} /></div>
          <div><span className="brand-name">SPARK</span><span className="brand-caption">RESEARCH ASSISTANT</span></div>
        </div>
        <button className="new-research" onClick={startNewResearch} type="button"><Icon name="plus" size={18} /> New research</button>
        <div className="history-heading"><span>Research history</span><span className="history-count">{sessions.length}</span></div>
        <div className="history-list">
          {historyLoading && <div className="history-empty">Loading history…</div>}
          {!historyLoading && sessions.length === 0 && <div className="history-empty">Your recent questions will appear here.</div>}
          {sessions.map((session) => (
            <button className={`history-item ${conversationId === session.conversation_id ? 'history-active' : ''}`} key={session.conversation_id} onClick={() => openConversation(session.conversation_id)} type="button">
              <span className="history-item-title">{session.title}</span>
              <span className="history-item-meta">{session.turn_count} {session.turn_count === 1 ? 'question' : 'questions'}</span>
            </button>
          ))}
        </div>
        <div className="sidebar-footer">
          <div className="index-status"><span className={`status-dot ${health ? 'ready-dot' : 'offline-dot'}`} />{health ? 'Research index ready' : 'API not connected'}</div>
          {health && <span>{health.publications.toLocaleString()} publications · {health.passages.toLocaleString()} passages</span>}
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb"><span>Biomedical literature</span><span className="breadcrumb-slash">/</span><strong>{answer ? 'Research results' : 'New question'}</strong></div>
          <div className="topbar-status"><span className={`status-dot ${health ? 'ready-dot' : 'offline-dot'}`} />{health ? 'Local evidence index connected' : 'Waiting for API'}</div>
        </header>

        <div className="workspace">
          {!answer && !loading && (
            <section className="welcome-panel">
              <div className="eyebrow"><span className="eyebrow-line" /> EVIDENCE-LED BIOMEDICAL RESEARCH</div>
              <h1>Start with a<br /><em>research question.</em></h1>
              <p className="welcome-copy">Search indexed biomedical literature and review the passages behind each finding.</p>
            </section>
          )}

          <section className={`question-composer ${answer || loading ? 'composer-compact' : ''}`}>
            <label htmlFor="research-question">Biomedical research question</label>
            <textarea
              id="research-question"
              maxLength={2000}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
                  event.preventDefault()
                  submitQuestion()
                }
              }}
              placeholder="Ask a question about published biomedical research…"
              rows={answer || loading ? 2 : 3}
              value={question}
            />
            <div className="composer-footer"><span>Evidence is limited to the currently indexed corpus.</span><button className="submit-button" disabled={loading || !question.trim()} onClick={() => submitQuestion()} type="button">{loading ? <><span className="spinner" /> Researching</> : <>Search literature <Icon name="arrow" size={16} /></>}</button></div>
          </section>

          {error && <div className="error-banner" role="alert"><strong>We couldn’t complete that request.</strong><span>{error}</span></div>}

          {loading && (
            <section aria-live="polite" className="loading-panel">
              <div className="loading-icon"><span className="spinner dark-spinner" /></div>
              <div><strong>Reviewing the indexed evidence</strong><p>Retrieving passages, checking claims, and preparing citations. CPU model inference can take a little while.</p></div>
            </section>
          )}

          {answer && !loading && (
            <div className="results-stack">
              <section className="answer-panel">
                <div className="section-kicker"><span className="kicker-icon"><Icon name="spark" size={16} /></span> SYNTHESIZED ANSWER <span className="verified-pill">Citation checked</span></div>
                <div className="answer-body">{renderCitedText(answer.answer)}</div>
                <div className="answer-footnote"><span>{answer.retrieved_count} passages reviewed</span><span>Claims shown only when supported by a retrieved passage</span></div>
              </section>

              {answer.themes?.length > 0 && (
                <section className="themes-section">
                  <div className="section-heading"><div><span className="small-kicker">DISCOVERED IN THIS RESULT SET</span><h2>Scientific themes</h2></div><span className="heading-note">Semantic groups from retrieved passages</span></div>
                  <div className="theme-grid">{answer.themes.map((theme) => <div className="theme-card" key={theme.cluster_id}><span className="theme-index">{theme.cluster_id}</span><strong>{theme.name}</strong><span>{theme.evidence_count} {theme.evidence_count === 1 ? 'passage' : 'passages'}</span></div>)}</div>
                </section>
              )}

              <section className="evidence-section">
                <div className="section-heading evidence-heading"><div><span className="small-kicker">SOURCE MATERIAL</span><h2>Evidence and findings</h2></div><span className="heading-note">Expand a record to inspect the supporting passage</span></div>
                <div className="evidence-tabs" role="tablist">
                  {tabs.map((tab) => <button aria-selected={activeTab === tab.id} className={`evidence-tab ${activeTab === tab.id ? 'tab-active' : ''} ${tab.id === 'conflicting' ? 'tab-conflict' : ''}`} key={tab.id} onClick={() => setActiveTab(tab.id)} role="tab" type="button">{tab.label}<span>{tab.count}</span></button>)}
                </div>
                <div className="evidence-list">
                  {activeTab === 'conflicting' && visibleEvidence.map((item) => <ConflictCard item={item} key={`${item.evidence_a}-${item.evidence_b}`} />)}
                  {activeTab !== 'conflicting' && visibleEvidence.map((item, index) => <EvidenceCard index={index} item={item} key={item.passage_id} />)}
                  {visibleEvidence.length === 0 && <div className="empty-evidence"><Icon name="book" size={20} /><strong>{activeTab === 'conflicting' ? 'No potential conflicts detected' : activeTab === 'supporting' ? 'No claim passed citation verification' : 'No inconclusive passages'}</strong><span>{activeTab === 'supporting' ? 'The retrieved passages may not answer this question, or the evidence check may not have found a direct match.' : 'This evidence group is empty for the current result set.'}</span></div>}
                </div>
              </section>

              {answer.follow_up_questions?.length > 0 && <section className="followups-section"><div className="section-heading"><div><span className="small-kicker">CONTINUE THE REVIEW</span><h2>Possible follow-up questions</h2></div></div><div className="followup-list">{answer.follow_up_questions.map((followup) => <button className="followup-button" key={followup} onClick={() => { setQuestion(followup); document.getElementById('research-question')?.focus() }} type="button"><span>{followup}</span><Icon name="arrow" size={15} /></button>)}</div></section>}

              {answer.limitations?.length > 0 && <details className="limitations"><summary>Coverage and model limitations</summary><ul>{answer.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul></details>}
            </div>
          )}
        </div>
        <footer className="page-footer"><span>SPARK biomedical research assistant</span><span>Evidence exploration · Not a clinical decision tool</span></footer>
      </main>
    </div>
  )
}

export default App
