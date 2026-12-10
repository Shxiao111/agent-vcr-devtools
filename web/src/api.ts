export type Trace = {
  id: string; name: string; created_at: number; parent_id: string | null; fork_step: number | null
  fork_mode: string | null; edits: Record<string, string> | null; status: string; cassette_path: string
  meta: Record<string, unknown>
}
export type TraceRow = Trace & { steps: number; llm_steps: number; mcp_steps: number; findings: number | null }
export type Summary = { title: string; text: string; tool_calls?: { id: string; name: string; args: unknown }[]; is_error?: boolean }
export type Step = {
  id: string; seq: number; kind: 'llm' | 'mcp' | 'alert' | 'message'; provider: string; endpoint: string
  request: unknown; response: unknown; status: number; stream: boolean; tool_name: string | null; is_write: boolean
  error: string | null; latency_ms: number; ttft_ms: number | null; usage: { input_tokens: number; output_tokens: number } | null
  replayed: boolean; meta: Record<string, unknown>; summary: Summary; system: string | null
}
export type Finding = { code: string; severity: string; step: number; root_step: number | null; message: string; mast: string; evidence: Record<string, unknown> }
export type Diagnosis = { trace_id: string; findings: Finding[]; root_cause_step: number | null; l2: Record<string, unknown> | null; tokens_used: number; elapsed_ms: number }
export type Child = { child_id: string; step: number; mode: string; edits: Record<string, string>; created_at: number }
export type TraceDetail = { trace: Trace; children: Child[]; steps: Step[]; diagnosis: Diagnosis | null }
export type Edits = { system_prompt?: string; tool_output?: string; model?: string }
export type ForkResult = {
  child_id: string; parent_id: string; step: number; mode: string; prefix_replayed: number; live_llm_calls: number
  live_tool_calls: number; blocked_writes: number; prefix_live_calls: number; elapsed_ms: number; output: string
}
export type DiffRow = {
  seq: number; changed: boolean
  a: (Summary & { kind: string; replayed: boolean }) | null; b: (Summary & { kind: string; replayed: boolean }) | null
  diff: { path: string; recorded: unknown; live: unknown }[]
}
export type SearchHit = { trace_id: string; seq: number; snippet: string }
export type BranchDiffData = { a: string; b: string; rows: DiffRow[]; first_divergence: number | null }

async function j<T>(r: Promise<Response>): Promise<T> {
  const res = await r
  if (!res.ok) throw new Error(`${res.status} ${(await res.text()).slice(0, 300)}`)
  return res.json() as Promise<T>
}
const post = (url: string, body?: unknown) =>
  fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })

export const api = {
  traces: () => j<TraceRow[]>(fetch('/api/traces')),
  trace: (id: string) => j<TraceDetail>(fetch(`/api/traces/${id}`)),
  remove: (id: string) => j<unknown>(fetch(`/api/traces/${id}`, { method: 'DELETE' })),
  fork: (id: string, step: number, mode: string, edits: Edits, allow_writes = false) =>
    j<ForkResult>(post(`/api/traces/${id}/fork`, { step, mode, edits, allow_writes })),
  diagnose: (id: string, l2 = false) => j<Diagnosis>(post(`/api/traces/${id}/diagnose?l2=${l2}`)),
  diff: (a: string, b: string) => j<BranchDiffData>(fetch(`/api/diff?a=${a}&b=${b}`)),
  search: (q: string) => j<SearchHit[]>(fetch(`/api/search?q=${encodeURIComponent(q)}`)),
}
