import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, type BranchDiffData, type Edits, type SearchHit, type TraceDetail, type TraceRow } from './api'
import { TraceList, Timeline } from './components/TraceTree'
import StepInspector from './components/StepInspector'
import ForkEditor, { type Prefill } from './components/ForkEditor'
import BranchDiff from './components/BranchDiff'

const H = ({ children }: { children: React.ReactNode }) =>
  <h2 className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-500">{children}</h2>

/** FTS5 snippet: hits are wrapped in STX/ETX (see SqliteStore.search). */
const Snippet = ({ s }: { s: string }) => <>{s.split(/\x02|\x03/).map((p, i) =>
  i % 2 ? <mark key={i} className="rounded bg-yellow-400/80 px-0.5 text-slate-950">{p}</mark> : <span key={i}>{p}</span>)}</>

export default function App() {
  const [traces, setTraces] = useState<TraceRow[]>([])
  const [sel, setSel] = useState<string | null>(null)
  const [detail, setDetail] = useState<TraceDetail | null>(null)
  const [step, setStep] = useState<number | null>(null)
  const [diff, setDiff] = useState<BranchDiffData | null>(null)
  const [view, setView] = useState<'inspect' | 'diff'>('inspect')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [q, setQ] = useState('')
  const [hits, setHits] = useState<SearchHit[] | null>(null)
  const [prefill, setPrefill] = useState<Prefill | null>(null)

  const refresh = useCallback(() => api.traces().then(setTraces).catch(e => setErr(String(e))), [])
  useEffect(() => { refresh() }, [refresh])
  useEffect(() => {
    if (!q.trim()) { setHits(null); return }
    const t = setTimeout(() => api.search(q).then(setHits).catch(e => setErr(String(e))), 250)
    return () => clearTimeout(t)
  }, [q])
  const load = useCallback(async (id: string, at?: number) => {
    setSel(id); setErr('')
    try {
      const d = await api.trace(id)
      setDetail(d)
      setStep(at ?? d.diagnosis?.root_cause_step ?? d.steps[0]?.seq ?? null)
      setDiff(d.trace.parent_id ? await api.diff(d.trace.parent_id, id) : null)
      setView(d.trace.parent_id && at == null ? 'diff' : 'inspect')  // a search hit jumps to its step, not the diff
    } catch (e) { setErr(String(e)) }
  }, [])

  const hitCount = useMemo(() => {
    const m = new Map<string, number>()
    for (const h of hits ?? []) m.set(h.trace_id, (m.get(h.trace_id) ?? 0) + 1)
    return m
  }, [hits])
  const shown = hits ? traces.filter(t => hitCount.has(t.id)) : traces
  const stepHits = useMemo(() => new Set((hits ?? []).filter(h => h.trace_id === sel).map(h => h.seq)), [hits, sel])

  const findings = detail?.diagnosis?.findings ?? []
  const root = detail?.diagnosis?.root_cause_step ?? null
  const l2 = detail?.diagnosis?.l2 as { step?: number; agent?: string; labels?: string[]; reason?: string; fork_action?: string; source?: string } | null | undefined
  const cur = useMemo(() => detail?.steps.find(s => s.seq === step) ?? null, [detail, step])
  const diagnose = async (useL2: boolean) => {
    if (!sel) return
    setBusy(true)
    try { await api.diagnose(sel, useL2); await load(sel); refresh() } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }
  const jumpToRoot = () => {
    if (root == null) return
    const f = findings.find(x => x.step === root) ?? findings.find(x => x.root_step === root)  // the finding AT the root step explains it best
    const hint = [f && `${f.code}: ${f.message}`, l2?.fork_action && `L2 suggests: ${l2.fork_action}`].filter(Boolean).join(' — ')
    setStep(root); setView('inspect'); setPrefill(p => ({ seq: root, hint: hint || 'diagnosed root cause', n: (p?.n ?? 0) + 1 }))
  }
  const onFork = async (mode: string, edits: Edits, allowWrites: boolean) => {
    const r = await api.fork(sel!, step!, mode, edits, allowWrites)
    await refresh()
    await load(r.child_id)
    return r
  }

  return (
    <div className="flex h-screen flex-col">
      <header className="flex items-center gap-3 border-b border-slate-800 bg-slate-900/60 px-4 py-2">
        <span className="font-bold text-sky-400">● agentvcr</span><span className="text-xs text-slate-500">Agent DevTools · record · replay · fork · diagnose</span>
        <button onClick={refresh} className="ml-auto rounded bg-slate-800 px-2 py-0.5 text-xs hover:bg-slate-700">refresh</button>
      </header>
      {err && <div className="bg-red-900/60 px-4 py-1 text-xs">{err} <button onClick={() => setErr('')}>✕</button></div>}
      <div className="flex min-h-0 flex-1">
        <aside className="flex w-72 shrink-0 flex-col border-r border-slate-800">
          <div className="border-b border-slate-800 p-2">
            <input value={q} onChange={e => setQ(e.target.value)} placeholder="Search prompts, tool args, outputs…" aria-label="Full-text search"
              className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs outline-none focus:border-sky-500" />
            {hits && <div className="mt-1 text-[10px] text-slate-500">{hits.length} hit(s) in {hitCount.size} trace(s)
              <button className="ml-2 underline" onClick={() => setQ('')}>clear</button></div>}
          </div>
          <div className="min-h-0 flex-1 overflow-auto">
            {traces.length === 0 && <p className="p-3 text-xs text-slate-500">No traces yet. Record one with <code>agentvcr run --record x.vcr.jsonl -- python agent.py</code></p>}
            <TraceList traces={shown} selected={sel} onSelect={id => load(id)} hits={hits ? hitCount : undefined} />
            {hits && hits.length > 0 && <div className="border-t border-slate-800 p-2">
              <H>Matches</H>
              {hits.map((h, i) => (
                <button key={i} onClick={() => load(h.trace_id, h.seq)}
                  className={`mb-1 block w-full rounded px-1.5 py-1 text-left text-[11px] hover:bg-slate-800 ${h.trace_id === sel && h.seq === step ? 'bg-slate-800' : ''}`}>
                  <span className="font-mono text-slate-500">{h.trace_id} #{h.seq}</span>
                  <div className="line-clamp-2 break-all text-slate-300"><Snippet s={h.snippet} /></div>
                </button>
              ))}
            </div>}
          </div>
        </aside>
        {detail && <>
          <section className="w-[28rem] shrink-0 overflow-auto border-r border-slate-800 p-3">
            <div className="mb-3 flex items-center gap-2 text-xs">
              <b className="truncate text-sm">{detail.trace.name || detail.trace.id}</b>
              <button disabled={busy} onClick={() => diagnose(false)} className="ml-auto rounded bg-red-700 px-2 py-0.5 hover:bg-red-600 disabled:opacity-50">Diagnose</button>
              <button disabled={busy} onClick={() => diagnose(true)} className="rounded bg-red-900 px-2 py-0.5 hover:bg-red-800 disabled:opacity-50" title="L1 + L2 attribution (uses AGENTVCR_L2_* if set)">+L2</button>
            </div>
            {detail.diagnosis && (
              <div className="mb-3 rounded-lg border border-red-800 bg-red-950/30 p-2 text-xs">
                {findings.length === 0 ? 'No findings.' : <>
                  <div className="flex items-center gap-2">
                    <span>{findings.length} finding(s)</span>
                    {root != null && <button onClick={jumpToRoot} title="Select the root-cause step and pre-fill the Fork editor"
                      className="ml-auto rounded bg-red-600 px-2 py-0.5 font-semibold text-white hover:bg-red-500">root cause #{root} → fix & fork</button>}
                  </div>
                  <ul className="mt-1 list-disc pl-4">{findings.map((f, i) => <li key={i}>
                    <button className="hover:underline" onClick={() => { setStep(f.step); setView('inspect') }}><b>{f.code}</b> @{f.step}</button>: {f.message}</li>)}</ul>
                  {l2 && <div className="mt-2 border-t border-red-900 pt-1 text-slate-300">
                    <b className="text-red-300">L2</b> <span className="text-slate-500">({l2.source})</span> step {l2.step} · {l2.agent} · {(l2.labels ?? []).join(', ')}
                    {l2.reason && <div>{l2.reason}</div>}
                    {l2.fork_action && <div className="text-violet-300">fix: {l2.fork_action}</div>}
                  </div>}
                </>}
              </div>
            )}
            <H>Steps · {detail.steps.length}</H>
            <Timeline steps={detail.steps} findings={findings} rootStep={root} hits={stepHits}
              forkStep={detail.trace.fork_step} selected={step} onSelect={s => { setStep(s); setView('inspect') }} />
          </section>
          <main className="min-w-0 flex-1 overflow-auto p-3">
            <div className="mb-3 flex gap-1 border-b border-slate-800 text-xs">
              {([['inspect', 'Inspector & Fork'], ['diff', 'Branch diff']] as const).map(([v, label]) => (
                <button key={v} disabled={v === 'diff' && !diff} onClick={() => setView(v)}
                  className={`-mb-px border-b-2 px-3 py-1 disabled:opacity-40 ${view === v ? 'border-sky-400 text-sky-300' : 'border-transparent text-slate-400 hover:text-slate-200'}`}>{label}</button>
              ))}
            </div>
            {view === 'diff' && diff && <BranchDiff data={diff} />}
            {view === 'inspect' && cur && <div className="space-y-4">
              <StepInspector step={cur} findings={findings.filter(f => f.step === cur.seq)} isRoot={cur.seq === root} />
              <ForkEditor step={cur} steps={detail.steps} hasAgent={!!detail.trace.meta.agent} onFork={onFork} prefill={prefill} />
            </div>}
          </main>
        </>}
      </div>
    </div>
  )
}
