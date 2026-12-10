// Headless-Chrome interaction smoke for the DevTools UI (Node >= 22: global WebSocket, no deps).
// usage: node eval/ui_smoke.mjs <ui_url> <cdp_port> <out_dir>
// Needs a running `agentvcr ui` whose home holds a diagnosed trace + one fork, and
// `chrome --headless=new --remote-debugging-port=<cdp_port>`. Exit 1 on any failed check / page error.
import { writeFileSync } from 'node:fs'

const [ui, port, out] = process.argv.slice(2)
const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json()
const ws = new WebSocket(target.webSocketDebuggerUrl)
await new Promise(r => ws.addEventListener('open', r, { once: true }))
let id = 0
const pending = new Map(), errors = [], results = []
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data)
  if (m.id) { pending.get(m.id)?.(m); pending.delete(m.id); return }
  if (m.method === 'Runtime.exceptionThrown') errors.push('exception: ' + m.params.exceptionDetails.exception?.description)
  if (m.method === 'Runtime.consoleAPICalled' && ['error', 'assert'].includes(m.params.type))
    errors.push('console.error: ' + m.params.args.map(a => a.value ?? a.description).join(' '))
  if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') errors.push('log: ' + m.params.entry.text)
})
const cdp = (method, params = {}) => new Promise(r => { pending.set(++id, r); ws.send(JSON.stringify({ id, method, params })) })
const js = async expr => {
  const r = await cdp('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })
  if (r.result.exceptionDetails) throw new Error(expr + ' -> ' + r.result.exceptionDetails.exception?.description)
  return r.result.result.value
}
const body = s => `document.body.innerText.includes(${JSON.stringify(s)})`
const sleep = ms => new Promise(r => setTimeout(r, ms))
const waitFor = async (expr, what, ms = 5000) => {
  for (const t0 = Date.now(); Date.now() - t0 < ms; await sleep(100)) try { if (await js(expr)) return true } catch { /* navigating / rejected: retry */ }
  return false
}
const check = async (name, expr) => {
  const ok = await waitFor(expr, name); results.push([ok, name])
  console.log(ok ? 'ok  ' : 'FAIL', name, ok ? '' : await js(`(${expr})`).catch(e => e.message))
}
const click = text => js(`(() => { const b = [...document.querySelectorAll('button')].find(b => b.textContent.includes(${JSON.stringify(text)})); b?.click(); return !!b })()`)
const shot = async name => writeFileSync(`${out}/${name}.png`, Buffer.from((await cdp('Page.captureScreenshot')).result.data, 'base64'))

await cdp('Runtime.enable'); await cdp('Log.enable'); await cdp('Page.enable')
await cdp('Browser.grantPermissions', { permissions: ['clipboardReadWrite', 'clipboardSanitizedWrite'], origin: new URL(ui).origin })
await cdp('Emulation.setFocusEmulationEnabled', { enabled: true })  // headless page is unfocused -> clipboard rejects
await cdp('Page.navigate', { url: ui })
await waitFor(`location.href.startsWith(${JSON.stringify(ui)}) && document.readyState === 'complete'`, 'load', 10000)

await check('trace list renders parent + fork (⑂)', `${body('fork@')} && ${body('⑂')}`)
// select the root trace (the row without ⑂, carrying the findings badge)
await js(`[...document.querySelectorAll('button')].find(b => b.querySelector('span[title="diagnosis findings"]') && !b.textContent.includes('⑂')).click()`)
await check('timeline + ROOT badge on diagnosed step', body('ROOT'))
await check('diagnosis panel offers root-cause jump', body('root cause #'))
await shot('1_trace')
await click('root cause #')
await check('ForkEditor prefilled with root-cause hint', body('Root cause:'))
await check('prefill ticks an edit checkbox', `[...document.querySelectorAll('input[type=checkbox]')].some(c => c.checked)`)
await check('StepInspector shows ROOT CAUSE badge', body('ROOT CAUSE'))
await shot('2_fork_prefill')
const det = `document.querySelectorAll('details')`
await check('JSON tree has foldable nodes', `${det}.length > 0`)
const before = await js(`[...${det}].filter(d => d.open).length`)
await js(`${det}[0].querySelector('summary').click()`)
await check('JSON node toggles on click', `[...${det}].filter(d => d.open).length !== ${before}`)
// record what reaches the clipboard (readText needs a real user gesture in headless)
await js(`(() => { const w = navigator.clipboard.writeText.bind(navigator.clipboard); navigator.clipboard.writeText = t => (window.__copied = t, w(t)) })()`)
await click('copy')
await check('copy button confirms', body('copied ✓'))
await check('copy sends the panel text', `(window.__copied ?? '').length > 20`)
await js(`(() => { const i = document.querySelector('input[aria-label="Full-text search"]');
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(i, 'db_insert');
  i.dispatchEvent(new Event('input', { bubbles: true })) })()`)
await check('FTS5 search shows <mark> snippets', `document.querySelectorAll('mark').length > 0`)
await check('trace rows get hit-count badges', `!!document.querySelector('span[title="search hits"]')`)
await shot('3_search')
await click('clear')
await js(`[...document.querySelectorAll('button')].find(b => b.textContent.includes('⑂')).click()`)
await check('fork opens BranchDiff header', body('first divergence at step'))
await shot('4_branch_diff')

ws.close()
for (const e of errors) console.log('PAGE ERROR', e)
const failed = results.filter(r => !r[0]).length
console.log(`${results.length - failed}/${results.length} checks passed, ${errors.length} page errors`)
process.exit(failed || errors.length ? 1 : 0)
