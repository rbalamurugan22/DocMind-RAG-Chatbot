// Shows one page of the user's own PDF in a dialog and highlights the source text.
// PDF.js only draws the pages. Its script sandbox is not installed, so scripts
// inside a PDF never run.
import * as pdfjs from "./pdfjs/pdf.min.mjs";

const lib = path => new URL(`./pdfjs/${path}`, import.meta.url).href;
pdfjs.GlobalWorkerOptions.workerSrc = lib("pdf.worker.min.mjs");

const dialog = document.createElement("dialog");
dialog.className = "viewer";
dialog.innerHTML = `
  <div class="viewer-bar">
    <span class="viewer-title"></span>
    <span class="viewer-tools">
      <button type="button" class="btn-small" data-do="prev" aria-label="Previous page">&#8249;</button>
      <span class="viewer-page"></span>
      <button type="button" class="btn-small" data-do="next" aria-label="Next page">&#8250;</button>
      <button type="button" class="btn-small" data-do="out" aria-label="Zoom out">&#8722;</button>
      <button type="button" class="btn-small" data-do="in" aria-label="Zoom in">+</button>
      <button type="button" class="btn-small" data-do="close">Close</button>
    </span>
  </div>
  <div class="viewer-note" role="status" hidden></div>
  <div class="viewer-scroll"><div class="viewer-sheet"><canvas></canvas></div></div>`;
document.body.appendChild(dialog);
const find = selector => dialog.querySelector(selector);
const title = find(".viewer-title"), pageLabel = find(".viewer-page"), note = find(".viewer-note");
const scroll = find(".viewer-scroll"), sheet = find(".viewer-sheet");
const button = name => find(`[data-do="${name}"]`);

let source, task, doc, pageNumber, zoom;
let drawing = 0; // a newer drawing makes an older, unfinished one obsolete

export async function openViewer(newSource) {
  stop();
  source = newSource;
  doc = null;
  pageNumber = source.page;
  zoom = 1;
  title.textContent = title.title = source.filename;
  pageLabel.textContent = "";
  sheet.hidden = true;
  setNote("Loading the page...");
  updateButtons();
  dialog.showModal();
  const thisTask = task = pdfjs.getDocument({
    url: `/pdf/${encodeURIComponent(source.file)}`,
    disableAutoFetch: true, // load only the parts needed for the shown page
    disableStream: true,
    disableWorkerRendering: true,
    enableXfa: false,
    cMapUrl: lib("cmaps/"),
    standardFontDataUrl: lib("standard_fonts/"),
    wasmUrl: lib("wasm/"),
    iccUrl: lib("iccs/"),
  });
  try {
    const loaded = await thisTask.promise;
    if (task !== thisTask) return;
    doc = loaded;
    await draw(true);
  } catch (e) {
    if (task === thisTask) showSnippet("The PDF could not be opened.");
  }
}

async function draw(jump = false) {
  if (!doc) return;
  const id = ++drawing;
  updateButtons();
  const page = await doc.getPage(pageNumber);
  if (id !== drawing) return;

  sheet.hidden = false;
  const width = page.getViewport({ scale: 1 }).width;
  const fit = Math.min((scroll.clientWidth - 24) / width, 1.6);
  const viewport = page.getViewport({ scale: fit * zoom });
  // Sharp on phone screens, but within the canvas size that phones can handle.
  const sharp = Math.min(window.devicePixelRatio || 1, Math.sqrt(12e6 / (viewport.width * viewport.height)));
  const canvas = document.createElement("canvas");
  canvas.width = Math.floor(viewport.width * sharp);
  canvas.height = Math.floor(viewport.height * sharp);
  await page.render({ canvas, viewport, transform: [sharp, 0, 0, sharp, 0, 0] }).promise;
  if (id !== drawing) return;

  let marks = [];
  if (pageNumber === source.page) {
    try {
      marks = findMarks((await page.getTextContent()).items, (source.snippet || "").split("\n…\n"), viewport);
    } catch (e) { /* the page is still shown, with the source text above it */ }
    if (id !== drawing) return;
  }
  sheet.style.width = `${viewport.width}px`;
  sheet.style.height = `${viewport.height}px`;
  sheet.replaceChildren(canvas, ...marks);

  if (pageNumber === source.page && !marks.length && source.snippet) {
    showSnippet("The source text could not be highlighted on this page.");
  } else {
    setNote("");
  }
  if (jump && marks.length) marks[0].scrollIntoView({ block: "center" });
  else if (jump) scroll.scrollTop = 0;
}

// ---- Finding the source text on the page ----
// The server and PDF.js read spaces and punctuation differently, so only letters
// and digits are compared.
function plain(text) {
  return text.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{M}\p{N}]/gu, "");
}

function findMarks(items, chunks, viewport) {
  let pageText = "";
  const where = []; // for each character of pageText: [item index, from, to] (0 to 1)
  items.forEach((item, index) => {
    const letters = [...(item.str || "")];
    letters.forEach((letter, i) => {
      for (const c of plain(letter)) {
        pageText += c;
        where.push([index, i / letters.length, (i + 1) / letters.length]);
      }
    });
  });

  const parts = new Map(); // item index -> [from, to]
  for (const chunk of chunks) {
    for (const [start, end] of findRanges(pageText, chunk)) {
      for (let i = start; i < end; i++) {
        const [index, from, to] = where[i];
        const part = parts.get(index);
        if (part) part[1] = Math.max(part[1], to);
        else parts.set(index, [from, to]);
      }
    }
  }
  return [...parts].map(([index, part]) => makeMark(items[index], part, viewport));
}

function findRanges(pageText, chunk) {
  const whole = plain(chunk);
  if (!whole) return [];
  const at = pageText.indexOf(whole);
  if (at >= 0) return [[at, at + whole.length]];

  // The reading order differs: look for the lines one by one.
  const ranges = [];
  let found = 0, last = 0;
  for (const line of chunk.split("\n").map(plain)) {
    if (line.length < 10) continue; // too short to be sure
    let i = pageText.indexOf(line, last);
    if (i < 0) i = pageText.indexOf(line);
    if (i < 0) continue;
    last = i + line.length;
    found += line.length;
    ranges.push([i, last]);
  }
  return found >= whole.length * 0.3 ? ranges : [];
}

function makeMark(item, [from, to], viewport) {
  const [a, b, c, d, x, y] = pdfjs.Util.transform(viewport.transform, item.transform);
  const height = Math.hypot(c, d), width = item.width * viewport.scale;
  const angle = Math.atan2(b, a);
  const mark = document.createElement("div");
  mark.className = "viewer-mark";
  mark.style.cssText = `left:${x + Math.cos(angle) * width * from}px; top:${y + Math.sin(angle) * width * from}px;`
    + `width:${width * (to - from)}px; height:${height * 1.2}px;`
    + `transform:rotate(${angle}rad) translateY(-80%); transform-origin:0 0;`;
  return mark;
}

// ---- Toolbar ----
function setNote(text) {
  note.textContent = text;
  note.hidden = !text;
}

function showSnippet(reason) {
  setNote(source.snippet ? `${reason} Source text:\n${source.snippet}` : reason);
}

function updateButtons() {
  pageLabel.textContent = doc ? `${pageNumber} / ${doc.numPages}` : "";
  button("prev").disabled = !doc || pageNumber <= 1;
  button("next").disabled = !doc || pageNumber >= doc.numPages;
  button("out").disabled = !doc || zoom <= 0.5;
  button("in").disabled = !doc || zoom >= 4;
}

function go(change) {
  pageNumber += change;
  scroll.scrollTop = 0;
  draw(pageNumber === source.page);
}

button("prev").addEventListener("click", () => go(-1));
button("next").addEventListener("click", () => go(1));
button("out").addEventListener("click", () => { zoom /= 1.25; draw(); });
button("in").addEventListener("click", () => { zoom *= 1.25; draw(); });
button("close").addEventListener("click", () => dialog.close());
// Also after the Esc key. The event comes a little late: by then the next source
// may already be open.
dialog.addEventListener("close", () => { if (!dialog.open) stop(); });

function stop() {
  drawing++;
  task?.destroy();
  task = doc = null;
  sheet.replaceChildren();
}
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (dialog.open) draw(); }, 200);
});
