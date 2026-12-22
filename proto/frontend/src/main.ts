import "./style.css";

type Kind =
  | "key"
  | "digit"
  | "symbol"
  | "candidate"
  | "association"
  | "completion"
  | "function"
  | "inert";

interface Cell {
  id: string;
  kind: Kind;
  label: string;
  weight: number;
  hint: string;
  inert: boolean;
  cell: number;
}

interface Snapshot {
  type: "state";
  cells: Cell[];
  focus: number;
  committed: string;
  cursor: number;
  preedit: string;
  mode: "chinese" | "english";
  layer: "letters" | "digits" | "symbols";
  keypad: "full" | "t9";
  shift: boolean;
  reveal: number;
  fullpage: boolean;
  counts: {
    candidates: number;
    predictions: number;
    completions: number;
  };
  event: { kind: string; text: string } | null;
}

interface WireError {
  type: "error";
  message: string;
}

const app = document.querySelector<HTMLDivElement>("#app")!;

app.innerHTML = `
  <div class="shell">
    <header class="top">
      <div class="brand">
        <span class="logo">b</span>
        <div>
          <h1>borcim</h1>
          <p>五键气泡输入</p>
        </div>
      </div>
      <div class="status" id="status" role="status" aria-live="polite" aria-atomic="true"></div>
    </header>

    <main class="stage">
      <section class="composition" id="composition">
        <div class="committed" id="committed"><span class="placeholder">输入文字…</span></div>
        <div class="preedit" id="preedit"></div>
      </section>
      <div
        class="grid"
        id="grid"
        role="grid"
        aria-label="气泡键盘"
        aria-rowcount="5"
        aria-colcount="8"
      ></div>
    </main>

    <footer class="bottom">
      <div class="hint" id="hint"><kbd>↑</kbd><kbd>↓</kbd><kbd>←</kbd><kbd>→</kbd> 移动 <kbd>Enter</kbd> 确认</div>
      <div class="connection" id="connection"><i></i><span>连接中</span></div>
    </footer>
  </div>
  <div class="toast" id="toast" role="status" aria-live="polite"></div>
`;

const grid = document.querySelector<HTMLDivElement>("#grid")!;
const committedEl = document.querySelector<HTMLDivElement>("#committed")!;
const preeditEl = document.querySelector<HTMLDivElement>("#preedit")!;
const statusEl = document.querySelector<HTMLDivElement>("#status")!;
const hintEl = document.querySelector<HTMLDivElement>("#hint")!;
const connectionEl = document.querySelector<HTMLDivElement>("#connection")!;
const toastEl = document.querySelector<HTMLDivElement>("#toast")!;

interface CellView {
  button: HTMLButtonElement;
  label: HTMLElement;
  sub: HTMLElement;
  prob: HTMLElement;
  baseClass: string;
  sig: string;
  focused: boolean;
  weight: number;
  kind: string;
  hasSub: boolean;
}

const views: CellView[] = [];
for (let i = 0; i < 40; i++) {
  const b = document.createElement("button");
  b.className = "cell empty";
  b.dataset.cell = String(i);
  b.type = "button";
  b.disabled = true;
  b.tabIndex = -1;
  b.setAttribute("role", "gridcell");
  b.setAttribute("aria-rowindex", String(Math.floor(i / 8) + 1));
  b.setAttribute("aria-colindex", String((i % 8) + 1));
  b.setAttribute("aria-selected", "false");
  b.innerHTML = `<span class="label"></span><span class="sub"></span><i class="prob"></i>`;
  b.addEventListener("click", () => {
    // Click by action id: a re-layout between paint and click cannot make the
    // click land on a different bubble.
    const action = b.dataset.action;
    if (action) send({ type: "click", action });
  });
  grid.appendChild(b);
  views.push({
    button: b,
    label: b.querySelector<HTMLElement>(".label")!,
    sub: b.querySelector<HTMLElement>(".sub")!,
    prob: b.querySelector<HTMLElement>(".prob")!,
    baseClass: "cell empty",
    sig: "empty",
    focused: false,
    weight: -1,
    kind: "",
    hasSub: false,
  });
}

// Bubble text is laid out by hand rather than with fixed font sizes: an 8x5
// grid has to stay readable from 55 px cells (1280x720 at 150% scaling) up to
// 140 px cells (a 1080p TV), and "展开 +6" or a 3-character candidate must not
// be clipped at either end. Font size is estimated from the glyph mix, then
// corrected once by measuring the real rendered width.
const FONT_CAP: Record<string, number> = {
  key: 34,
  digit: 32,
  symbol: 28,
  function: 23,
  candidate: 36,
  association: 32,
  completion: 30,
};

function textUnits(text: string): number {
  let units = 0;
  for (const ch of text) {
    units += (ch.codePointAt(0) ?? 0) >= 0x2e80 ? 1 : 0.56;
  }
  return Math.max(0.5, units);
}

function fitLabel(
  text: string,
  kind: string,
  hasSub: boolean,
  cellW: number,
  cellH: number,
): { size: number; wrap: boolean } {
  const availW = Math.max(10, cellW - 12);
  const availH = Math.max(10, cellH - 12 - (hasSub ? 10 : 0));
  const units = textUnits(text);
  const byWidth = (availW / units) * 0.94;
  const byHeight = availH / 1.16;
  const cap = FONT_CAP[kind] ?? 26;

  if (byWidth < 11 && units >= 4) {
    // A long word would be unreadable on one line in a small cell; wrap it
    // over two or three lines instead of shrinking to 7 px.
    let size = Math.min(cap, 24, availW / 3);
    const perLine = Math.max(1, Math.floor(availW / size));
    const lines = Math.ceil(units / perLine);
    size = Math.min(size, availH / (lines * 1.08));
    return { size: Math.max(10, size), wrap: true };
  }

  return { size: Math.max(8, Math.min(cap, byWidth, byHeight)), wrap: false };
}

function applyFonts(): void {
  const cellW = views[0].button.clientWidth;
  const cellH = views[0].button.clientHeight;
  if (cellW <= 0 || cellH <= 0) return;
  const sizes: number[] = new Array(40).fill(0);

  // Pass 1: all writes. Only the first cell is measured because every cell in
  // the grid has identical dimensions.
  for (let i = 0; i < 40; i++) {
    const view = views[i];
    if (view.baseClass === "cell empty") continue;
    const fit = fitLabel(view.label.textContent ?? "", view.kind, view.hasSub, cellW, cellH);
    view.label.classList.toggle("wrap", fit.wrap);
    view.label.style.fontSize = `${fit.size.toFixed(2)}px`;
    sizes[i] = fit.wrap ? 0 : fit.size;
  }

  // Pass 2: one read layout, then shrink only the single-line labels the
  // estimate missed.
  const fixes: Array<[HTMLElement, number]> = [];
  for (let i = 0; i < 40; i++) {
    if (!sizes[i]) continue;
    const labelEl = views[i].label;
    if (labelEl.clientWidth > 0 && labelEl.scrollWidth > labelEl.clientWidth + 1) {
      fixes.push([labelEl, sizes[i] * (labelEl.clientWidth / labelEl.scrollWidth) * 0.97]);
    }
  }
  for (const [labelEl, size] of fixes) {
    labelEl.style.fontSize = `${Math.max(7.5, size).toFixed(2)}px`;
  }
}

function send(message: unknown) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(message));
  }
}

function setConnection(text: string, state: "ok" | "wait" | "bad") {
  connectionEl.className = `connection ${state}`;
  connectionEl.querySelector("span")!.textContent = text;
}

function toast(text: string) {
  toastEl.textContent = text;
  toastEl.classList.add("show");
  window.setTimeout(() => toastEl.classList.remove("show"), 900);
}

let lastCommitted: string | null = null;
let lastCursor = -1;
let lastPreedit: string | null = null;
let lastStatus = "";
let lastHint = "";

function hintMarkup(state: Snapshot): string {
  const move = `<kbd>↑</kbd><kbd>↓</kbd><kbd>←</kbd><kbd>→</kbd> 移动 <kbd>Enter</kbd> 确认`;
  if (state.keypad === "t9" && state.layer === "letters") {
    return (
      `<span class="key-hint"><kbd>2</kbd>–<kbd>9</kbd> 字母组</span>` +
      `<span class="key-hint"><kbd>0</kbd> 空格</span>` +
      `<span class="key-hint"><kbd>1</kbd> 符号</span>` +
      move
    );
  }
  if (state.layer === "digits") {
    return `<span class="key-hint"><kbd>0</kbd>–<kbd>9</kbd> 直输数字</span>` + move;
  }
  return move;
}

function render(state: Snapshot) {
  if (state.committed !== lastCommitted || state.cursor !== lastCursor) {
    lastCommitted = state.committed;
    lastCursor = state.cursor;
    const committed = state.committed;
    if (committed) {
      const cursor = Math.max(0, Math.min(committed.length, state.cursor ?? committed.length));
      if (cursor < committed.length) {
        committedEl.innerHTML =
          escapeHtml(committed.slice(0, cursor)) +
          `<b class="caret inline"></b>` +
          escapeHtml(committed.slice(cursor));
      } else {
        committedEl.textContent = committed;
      }
    } else {
      committedEl.innerHTML = `<span class="placeholder">输入文字…</span>`;
    }
    committedEl.scrollTop = committedEl.scrollHeight;
  }

  if (state.preedit !== lastPreedit) {
    lastPreedit = state.preedit;
    if (state.preedit) {
      preeditEl.innerHTML = `<span>${escapeHtml(state.preedit)}</span><b class="caret"></b>`;
    } else {
      preeditEl.innerHTML = "";
    }
  }

  const modeLabel = state.mode === "chinese" ? "中文" : "英文";
  const layerLabel = state.layer === "letters" ? "字母" : state.layer === "digits" ? "数字" : "符号";
  const keypadLabel = state.keypad === "t9" ? "九键" : "26键";
  const keypadChip =
    state.layer === "letters"
      ? `<span class="chip keypad-${state.keypad}">${keypadLabel}</span>`
      : "";
  const counts = state.preedit
    ? `候选 ${state.counts.candidates}`
    : state.counts.predictions
      ? `联想 ${state.counts.predictions}`
      : "";
  const completions = state.counts.completions ? `补全 ${state.counts.completions}` : "";
  const statusHtml = `
    <span class="chip mode-${state.mode}">${modeLabel}</span>
    <span class="chip">${layerLabel}</span>
    ${keypadChip}
    ${state.shift ? `<span class="chip">ABC</span>` : ""}
    ${counts ? `<span class="chip accent">${counts}</span>` : ""}
    ${completions ? `<span class="chip complete">${completions}</span>` : ""}
    ${state.fullpage ? `<span class="chip accent">全页</span>` : ""}
  `;
  if (statusHtml !== lastStatus) {
    lastStatus = statusHtml;
    statusEl.innerHTML = statusHtml;
  }
  const hint = hintMarkup(state);
  if (hint !== lastHint) {
    lastHint = hint;
    hintEl.innerHTML = hint;
  }

  let fontsDirty = false;
  const poppers: HTMLButtonElement[] = [];
  for (let i = 0; i < 40; i++) {
    const cell = state.cells[i];
    const view = views[i];
    const empty = !cell || cell.inert;
    const focused = !empty && i === state.focus;

    if (empty) {
      if (view.sig !== "empty" || view.baseClass !== "cell empty") {
        view.button.className = "cell empty";
        view.button.disabled = true;
        view.button.dataset.action = "";
        view.button.setAttribute("aria-label", "");
        view.button.setAttribute("aria-selected", "false");
        view.label.textContent = "";
        view.sub.textContent = "";
        view.sub.classList.remove("shortcut");
        view.prob.style.width = "0%";
        view.sig = "empty";
        view.baseClass = "cell empty";
        view.focused = false;
        view.weight = -1;
        view.kind = "";
        view.hasSub = false;
        fontsDirty = true;
      }
      continue;
    }

    const sig = `${cell.id}|${cell.kind}|${cell.label}|${cell.hint}`;
    const contentChanged = sig !== view.sig;
    const baseClass = `cell kind-${cell.kind}`;
    if (baseClass !== view.baseClass) {
      view.baseClass = baseClass;
      view.focused = focused;
      view.button.className = focused ? `${baseClass} focus` : baseClass;
    } else if (focused !== view.focused) {
      view.focused = focused;
      view.button.classList.toggle("focus", focused);
    }
    if (view.button.disabled) view.button.disabled = false;
    if (view.button.dataset.action !== cell.id) view.button.dataset.action = cell.id;
    const selected = focused ? "true" : "false";
    if (view.button.getAttribute("aria-selected") !== selected) {
      view.button.setAttribute("aria-selected", selected);
    }

    if (contentChanged) {
      if (view.sig !== "empty") poppers.push(view.button);
      view.sig = sig;
      view.label.textContent = cell.label;
      const hasSub =
        cell.kind !== "candidate" && cell.kind !== "association" && cell.hint !== "";
      view.sub.textContent = hasSub ? cell.hint : "";
      // A digit under a key/function bubble is a physical digit shortcut
      // (nine-key groups, 0 space, 1 symbols); draw it as a corner keycap.
      view.sub.classList.toggle("shortcut", hasSub && /^[0-9]$/.test(cell.hint));
      view.hasSub = hasSub;
      view.kind = cell.kind;
      view.button.setAttribute("aria-label", cell.hint ? `${cell.label} ${cell.hint}` : cell.label);
      fontsDirty = true;
    }
    if (cell.weight !== view.weight) {
      view.weight = cell.weight;
      view.button.style.setProperty("--p", String(Math.max(0.02, Math.min(1, cell.weight))));
      view.prob.style.width = `${Math.min(100, Math.round(cell.weight * 140))}%`;
    }
  }

  if (poppers.length) {
    for (const el of poppers) el.classList.remove("pop");
    void grid.offsetWidth;
    for (const el of poppers) el.classList.add("pop");
  }
  if (fontsDirty) applyFonts();

  if (state.event && (state.event.kind === "commit" || state.event.kind === "complete") && state.event.text) {
    toast(`${state.event.kind === "commit" ? "上屏" : "补全"}：${state.event.text}`);
  }
}

function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

let socket: WebSocket | null = null;
let retry = 0;

// Debug/demo hook: ?auto=nihao! types n,i,h,a,o and presses Enter.
// With commas, each token is an action id instead: ?auto=yi,fn:expand,fn:fullpage
// Handy for screenshots and for rehearsing the five-key flow.
const autoParam = new URLSearchParams(location.search).get("auto");
let autoQueue: string[] | null = autoParam
  ? autoParam.includes(",")
    ? autoParam.split(",")
    : [...autoParam]
  : null;
let autoBusy = false;

function pumpAuto(state: Snapshot) {
  if (!autoQueue || autoBusy) return;
  while (autoQueue[0] === "!") {
    autoQueue.shift();
    autoBusy = true;
    send({ type: "key", key: "enter" });
    return;
  }
  const token = autoQueue[0];
  if (token === undefined) return;
  const target =
    state.cells.find((c) => c.id === token) ??
    state.cells.find((c) => c.id === `letter:${token}`);
  if (!target) return;
  autoQueue.shift();
  autoBusy = true;
  send({ type: "click", action: target.id });
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${proto}://${location.host}/ws`);
  setConnection("连接中", "wait");

  socket.addEventListener("open", () => {
    retry = 0;
    setConnection("已连接", "ok");
  });
  socket.addEventListener("message", (event) => {
    const data = JSON.parse(event.data) as Snapshot | WireError;
    if (data.type === "error") {
      toast(data.message);
      return;
    }
    autoBusy = false;
    render(data);
    pumpAuto(data);
  });
  socket.addEventListener("close", () => {
    setConnection("重连中", "bad");
    retry = Math.min(retry + 1, 5);
    window.setTimeout(connect, retry * 700);
  });
  socket.addEventListener("error", () => socket?.close());
}

const keyMap: Record<string, string> = {
  ArrowUp: "up",
  ArrowDown: "down",
  ArrowLeft: "left",
  ArrowRight: "right",
  Enter: "enter",
  // Debug convenience on a PC keyboard; the TV remote only sends the five keys.
  Backspace: "backspace",
  Escape: "escape",
  " ": "space",
};

// Physical digit keys are sent by name; the core decides whether they mean a
// nine-key letter group, space/symbols or a direct digit in the current layer.
function digitKey(event: KeyboardEvent): string | null {
  if (event.key.length === 1 && event.key >= "0" && event.key <= "9") {
    return event.key;
  }
  // Some TV/remote webviews report the physical code with an unknown key.
  // Do not fall back for shifted symbols such as "@" on a PC layout.
  if (
    (event.key === "" || event.key === "Unidentified") &&
    /^(?:Digit|Numpad)[0-9]$/.test(event.code)
  ) {
    return event.code.slice(-1);
  }
  return null;
}

window.addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.altKey || event.metaKey) return;
  const key = keyMap[event.key] ?? digitKey(event);
  if (!key) return;
  event.preventDefault();
  if (event.repeat && key !== "up" && key !== "down" && key !== "left" && key !== "right") return;
  send({ type: "key", key });
});

let resizeTimer = 0;
window.addEventListener("resize", () => {
  window.clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(applyFonts, 100);
});

connect();
