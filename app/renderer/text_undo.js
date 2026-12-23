// ↶ Undo / redo in the prompt boxes (Create, Image to image and every other text box).
// The browser's own undo forgets a box's history as soon as the app changes its text (🎨 Styles, ✨ Enhance, 🎞 Film
// looks, presets, ↺ Use again…), so ⌘Z often had nothing left to undo. This keeps a history for each box that has both:
// your typing (grouped into words, like a text editor) and the app's changes (one step each, found when you come back
// to the box or press ⌘Z). ⌘Z / ⇧⌘Z and Edit → Undo / Redo use it; elsewhere they do what they did before.
(function () {
  const MAX = 300;          // steps kept per box
  const MERGE_MS = 900;     // typing within this of the last keystroke joins the same step…
  const hist = new WeakMap();
  let applying = false;
  let lastHandled = 0;

  function editable(el) {
    if (!el || el.disabled || el.readOnly) return false;
    if (el.tagName === "TEXTAREA") return true;
    return el.tagName === "INPUT" && /^(text|search|url|email|)$/i.test(el.type || "");
  }

  function entry(el) {
    let h = hist.get(el);
    if (!h) { h = { stack: [el.value], idx: 0, at: 0, typing: false }; hist.set(el, h); }
    return h;
  }

  function push(h, v) {
    h.stack.length = h.idx + 1;  // a new change drops what could be redone
    h.stack.push(v);
    if (h.stack.length > MAX) h.stack.shift();
    h.idx = h.stack.length - 1;
  }

  // the app changed the text (no typing): that's a step of its own
  function sync(el) {
    const h = entry(el);
    if (el.value !== h.stack[h.idx]) { push(h, el.value); h.typing = false; }
    return h;
  }

  function onInput(e) {
    const el = e.target;
    if (applying || !editable(el)) return;
    const h = entry(el);
    const v = el.value, prev = h.stack[h.idx], now = Date.now();
    if (v === prev) return;
    // …unless a word just ended (a space or punctuation typed), the change wasn't typing (paste, cut, drop),
    // or it was a big jump
    const typed = e.inputType === "insertText" || e.inputType === "deleteContentBackward" || e.inputType === "deleteContentForward";
    const wordEnd = e.inputType === "insertText" && /[\s.,;:!?]$/.test(e.data || "");
    if (typed && h.typing && now - h.at < MERGE_MS && h.idx > 0 && Math.abs(v.length - prev.length) <= 2) {
      h.stack[h.idx] = v;
    } else {
      push(h, v);
    }
    h.typing = typed && !wordEnd;
    h.at = now;
  }

  function caretFor(oldV, newV) {  // where the text changed: the caret goes to the end of the changed part
    let p = 0;
    while (p < oldV.length && p < newV.length && oldV[p] === newV[p]) p++;
    let s = 0;
    while (s < oldV.length - p && s < newV.length - p && oldV[oldV.length - 1 - s] === newV[newV.length - 1 - s]) s++;
    return newV.length - s;
  }

  function apply(el, v) {
    const old = el.value;
    applying = true;
    try {
      el.value = v;
      el.dispatchEvent(new Event("input", { bubbles: true }));  // (Vue's v-model hears it)
    } finally {
      applying = false;
    }
    const c = caretFor(old, v);
    try { el.setSelectionRange(c, c); } catch { /* some inputs have no selection */ }
  }

  // "undo" / "redo" on the focused box -> true when it was a box (done, or nothing left to do there)
  function run(what, el) {
    el = el || document.activeElement;
    if (!editable(el)) return false;
    const h = sync(el);
    h.typing = false;
    if (what === "undo" && h.idx > 0) apply(el, h.stack[--h.idx]);
    else if (what === "redo" && h.idx < h.stack.length - 1) apply(el, h.stack[++h.idx]);
    lastHandled = Date.now();
    return true;
  }

  function onKey(e) {
    if (!(e.metaKey || e.ctrlKey) || e.altKey) return;
    const k = (e.key || "").toLowerCase();
    const what = k === "z" ? (e.shiftKey ? "redo" : "undo") : k === "y" && !e.metaKey ? "redo" : null;
    if (!what || !editable(e.target)) return;
    e.preventDefault();
    e.stopPropagation();
    run(what, e.target);
  }

  function install() {
    document.addEventListener("focusin", (e) => { if (editable(e.target)) sync(e.target); }, true);
    document.addEventListener("input", onInput, true);
    document.addEventListener("keydown", onKey, true);
  }

  const api = { install, run, editable, caretFor,
                handledRecently: (ms = 150) => Date.now() - lastHandled < ms,  // (the Edit menu after the key did it)
                _hist: (el) => hist.get(el) };
  if (typeof window !== "undefined") window.TextUndo = api;
  if (typeof module !== "undefined") module.exports = api;
})();
