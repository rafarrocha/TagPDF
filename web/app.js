/* TagPDF - inferência YOLOv8 ONNX no navegador.
   Usa pdf.js para renderizar, OpenCV.js para CLAHE+Otsu, onnxruntime-web
   para inferência YOLO, Tesseract.js para OCR de tags. */

const MSG = document.getElementById('msg');
const BAR = document.getElementById('bar');
const CFG = {
  pdfInput: document.getElementById('pdf-input'),
  pageNum: document.getElementById('page-num'),
  dpi: document.getElementById('dpi'),
  conf: document.getElementById('conf'),
  ocr: document.getElementById('ocr-on'),
  minSize: document.getElementById('min-size-ratio'),
  device: document.getElementById('device'),
  runBtn: document.getElementById('run-btn'),
};
const RESULTS = document.getElementById('results');
const COUNTS = document.getElementById('counts');
const CANVAS = document.getElementById('result-canvas');
const CTX = CANVAS.getContext('2d', { willReadFrequently: true });

let session = null;
let sessionProvider = null;  // 'webgpu' | 'wasm'
let webgpuOk = false;
let metadata = null;
let lastResult = null;  // { detections, pdfName }
let zoom = 1.0;
const ZOOM_MIN = 0.05;
const ZOOM_MAX = 8;

const COLORS = [
  '#ff3b30', '#34c759', '#007aff', '#ff9500',
  '#af52de', '#5ac8fa', '#ff2d55',
];

function log(msg) {
  console.log(msg);
  MSG.textContent += msg + '\n';
  MSG.scrollTop = MSG.scrollHeight;
}

function setProgress(v) {
  BAR.value = Math.max(0, Math.min(100, v));
}

function waitFor(cond, timeoutMs = 30000) {
  return new Promise((resolve, reject) => {
    const t0 = Date.now();
    const it = setInterval(() => {
      if (cond()) { clearInterval(it); resolve(); }
      else if (Date.now() - t0 > timeoutMs) {
        clearInterval(it);
        reject(new Error('timeout aguardando dependência'));
      }
    }, 100);
  });
}

async function ensureSession(wantedProvider) {
  /* Cria ou recria a sessao ONNX se o provider mudou.
     wantedProvider: 'webgpu' ou 'wasm'. Faz fallback para wasm se webgpu falhar. */
  if (session && sessionProvider === wantedProvider) return;
  log(`[modelo] criando sessao (${wantedProvider})...`);
  const providers = wantedProvider === 'webgpu'
    ? ['webgpu', 'wasm']
    : ['wasm'];
  try {
    session = await ort.InferenceSession.create('modelo.onnx', {
      executionProviders: providers,
      graphOptimizationLevel: 'all',
    });
    sessionProvider = wantedProvider;
    log(`      provider ativo: ${wantedProvider}`);
    log(`      entradas=${session.inputNames.join(',')} saidas=${session.outputNames.join(',')}`);
  } catch (e) {
    if (wantedProvider === 'webgpu') {
      log(`[aviso] WebGPU falhou (${e.message}), caindo para WASM`);
      session = await ort.InferenceSession.create('modelo.onnx', {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      sessionProvider = 'wasm';
      CFG.device.value = 'wasm';
      log('      provider ativo: wasm (fallback)');
    } else {
      throw e;
    }
  }
}

async function init() {
  MSG.textContent = '';
  log('[1/4] aguardando OpenCV.js...');
  try {
    await waitFor(() => window.cvLoaded === true && window.cv && window.cv.Mat);
  } catch (e) { log('[aviso] OpenCV.js demorou — seguindo sem CLAHE'); }

  log('[2/4] configurando pdf.js...');
  if (!window.pdfjsLib) {
    log('[erro] pdf.js não carregou');
    return;
  }
  pdfjsLib.GlobalWorkerOptions.workerSrc =
    'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';

  log('[3/4] carregando modelo.json...');
  try {
    metadata = await fetch('modelo.json').then(r => {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    });
    document.getElementById('legend-img').src = 'modelo.legend.png';
    log(`      classes: ${metadata.classes.join(', ')}`);
    log(`      img_size=${metadata.img_size}, dpi treino=${metadata.dpi}`);
    CFG.dpi.value = metadata.dpi;
    if (typeof metadata.default_conf === 'number') {
      CFG.conf.value = metadata.default_conf;
    }
    if (typeof metadata.default_min_size_ratio === 'number') {
      CFG.minSize.value = metadata.default_min_size_ratio;
    }
  } catch (e) {
    log('[erro] não consegui ler modelo.json — verifique se foi exportado pelo train e está no folder web/');
    return;
  }

  log('[4/4] verificando WebGPU...');
  if ('gpu' in navigator && typeof navigator.gpu?.requestAdapter === 'function') {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      webgpuOk = adapter !== null;
    } catch (e) { webgpuOk = false; }
  }
  log(`      WebGPU disponivel: ${webgpuOk}`);
  if (!webgpuOk) {
    // desabilita opcao GPU no select se nao houver suporte
    const gpuOpt = CFG.device.querySelector('option[value="webgpu"]');
    if (gpuOpt) {
      gpuOpt.disabled = true;
      gpuOpt.textContent = 'GPU (WebGPU) — indisponível';
    }
    CFG.device.value = 'wasm';
  }

  // Pre-carrega a sessao com o provider escolhido (default GPU)
  try {
    await ensureSession(CFG.device.value);
  } catch (e) {
    log('[erro] falha ao carregar modelo.onnx: ' + e.message);
    return;
  }

  CFG.runBtn.disabled = false;
  log('[ok] pronto. Selecione um PDF e clique Detectar.');
}

async function loadPdfPage(file, pageNum, dpi) {
  /* Renderiza a pagina e devolve canvas + page + viewport (page e viewport
     servem para extrair texto embutido). */
  const buf = await file.arrayBuffer();
  const pdf = await pdfjsLib.getDocument({ data: buf }).promise;
  if (pageNum < 1 || pageNum > pdf.numPages) {
    throw new Error(`página ${pageNum} fora do intervalo 1-${pdf.numPages}`);
  }
  const page = await pdf.getPage(pageNum);
  const scale = dpi / 72.0;
  const viewport = page.getViewport({ scale });
  const c = document.createElement('canvas');
  c.width = Math.ceil(viewport.width);
  c.height = Math.ceil(viewport.height);
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, c.width, c.height);
  await page.render({ canvasContext: ctx, viewport }).promise;
  return { canvas: c, page, viewport };
}

async function extractPdfTextItems(page, viewport) {
  /* Devolve [{x, y, w, h, str}] em coordenadas do canvas renderizado.
     Filtra textos vazios. */
  const tc = await page.getTextContent();
  const items = [];
  for (const item of tc.items) {
    const str = (item.str || '').trim();
    if (!str) continue;
    // Combina o transform do item com o do viewport para obter coords no canvas
    const tx = pdfjsLib.Util.transform(viewport.transform, item.transform);
    const fontHeight = Math.hypot(tx[2], tx[3]) || 10;
    const x = tx[4];
    const yBase = tx[5];
    const w = (item.width || (str.length * fontHeight * 0.55)) * viewport.scale;
    const h = fontHeight;
    items.push({ x: x, y: yBase - h, w: w, h: h, str: str });
  }
  return items;
}

function findTextInBox(items, det) {
  /* Concatena strings dos itens cujo centro esta dentro da bbox de det,
     em ordem de leitura. Devolve '' se nada cair dentro. */
  const x1 = det.x, y1 = det.y;
  const x2 = det.x + det.w, y2 = det.y + det.h;
  const inside = [];
  for (const t of items) {
    const cx = t.x + t.w / 2;
    const cy = t.y + t.h / 2;
    if (cx >= x1 && cx <= x2 && cy >= y1 && cy <= y2) {
      inside.push(t);
    }
  }
  if (inside.length === 0) return '';
  // Agrupa por linha (top y proximo) e ordena cada linha por x
  inside.sort((a, b) => a.y - b.y);
  const lines = [];
  for (const t of inside) {
    const last = lines.length ? lines[lines.length - 1] : null;
    if (last && Math.abs(t.y - last[0].y) < Math.max(t.h * 0.5, 4)) {
      last.push(t);
    } else {
      lines.push([t]);
    }
  }
  const parts = [];
  for (const line of lines) {
    line.sort((a, b) => a.x - b.x);
    parts.push(line.map(t => t.str).join(' '));
  }
  return parts.join(' ').trim();
}

function preprocessCanvas(srcCanvas) {
  /* CLAHE + Otsu via OpenCV.js. Devolve um canvas binário (preto/branco). */
  if (!window.cv || !window.cv.Mat) {
    log('[aviso] OpenCV.js indisponível, devolvendo grayscale simples');
    const c = document.createElement('canvas');
    c.width = srcCanvas.width; c.height = srcCanvas.height;
    const ctx = c.getContext('2d');
    ctx.filter = 'grayscale(1) contrast(1.5)';
    ctx.drawImage(srcCanvas, 0, 0);
    return c;
  }
  const src = cv.imread(srcCanvas);
  const gray = new cv.Mat();
  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  src.delete();

  const clahe = new cv.CLAHE(3.0, new cv.Size(8, 8));
  const enhanced = new cv.Mat();
  clahe.apply(gray, enhanced);
  gray.delete(); clahe.delete();

  const blurred = new cv.Mat();
  cv.GaussianBlur(enhanced, blurred, new cv.Size(3, 3), 0);
  enhanced.delete();

  const bw = new cv.Mat();
  cv.threshold(blurred, bw, 0, 255,
               cv.THRESH_BINARY + cv.THRESH_OTSU);
  blurred.delete();

  // auto-inverte se fundo for escuro
  const meanScalar = cv.mean(bw);
  if (meanScalar[0] < 127) cv.bitwise_not(bw, bw);

  const out = document.createElement('canvas');
  out.width = bw.cols; out.height = bw.rows;
  cv.imshow(out, bw);
  bw.delete();
  return out;
}

function tilePositions(W, H, size, overlap) {
  const stride = Math.max(1, Math.floor(size * (1 - overlap)));
  const xs = [];
  for (let x = 0; x < Math.max(1, W - size + 1); x += stride) xs.push(x);
  if (W > size && xs[xs.length - 1] !== W - size) xs.push(W - size);
  if (W <= size) xs.length = 0, xs.push(0);
  const ys = [];
  for (let y = 0; y < Math.max(1, H - size + 1); y += stride) ys.push(y);
  if (H > size && ys[ys.length - 1] !== H - size) ys.push(H - size);
  if (H <= size) ys.length = 0, ys.push(0);
  return { xs, ys };
}

function tileToTensor(srcCanvas, x, y, size) {
  /* Recorta size x size do canvas, normaliza para [0,1] e converte para
     tensor float32 NCHW [1,3,size,size] em ordem RGB. */
  const t = document.createElement('canvas');
  t.width = size; t.height = size;
  const ctx = t.getContext('2d');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(srcCanvas, x, y, size, size, 0, 0, size, size);
  const img = ctx.getImageData(0, 0, size, size).data;
  const N = size * size;
  const arr = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    arr[i] = img[i * 4] / 255.0;             // R
    arr[N + i] = img[i * 4 + 1] / 255.0;     // G
    arr[2 * N + i] = img[i * 4 + 2] / 255.0; // B
  }
  return new ort.Tensor('float32', arr, [1, 3, size, size]);
}

function decodeYoloOutput(out, conf, nc, imgSize) {
  /* YOLOv8 ONNX output: [1, 4+nc, 8400] em coords pixels do tile.
     Devolve lista de boxes locais (x1,y1,x2,y2,score,cls). */
  const data = out.data;
  const dims = out.dims; // [1, 4+nc, N]
  const N = dims[2];
  const stride = N;
  const boxes = [];
  for (let i = 0; i < N; i++) {
    let bestS = -1, bestC = -1;
    for (let c = 0; c < nc; c++) {
      const s = data[(4 + c) * stride + i];
      if (s > bestS) { bestS = s; bestC = c; }
    }
    if (bestS < conf) continue;
    const cx = data[0 * stride + i];
    const cy = data[1 * stride + i];
    const w = data[2 * stride + i];
    const h = data[3 * stride + i];
    const x1 = Math.max(0, cx - w / 2);
    const y1 = Math.max(0, cy - h / 2);
    const x2 = Math.min(imgSize, cx + w / 2);
    const y2 = Math.min(imgSize, cy + h / 2);
    boxes.push([x1, y1, x2, y2, bestS, bestC]);
  }
  return boxes;
}

function nms(boxes, iouThresh) {
  if (boxes.length === 0) return [];
  // por classe
  const byCls = new Map();
  for (const b of boxes) {
    if (!byCls.has(b[5])) byCls.set(b[5], []);
    byCls.get(b[5]).push(b);
  }
  const kept = [];
  for (const [cls, arr] of byCls) {
    arr.sort((a, b) => b[4] - a[4]);
    const used = new Array(arr.length).fill(false);
    for (let i = 0; i < arr.length; i++) {
      if (used[i]) continue;
      kept.push(arr[i]);
      const a = arr[i];
      const aA = (a[2] - a[0]) * (a[3] - a[1]);
      for (let j = i + 1; j < arr.length; j++) {
        if (used[j]) continue;
        const b = arr[j];
        const x1 = Math.max(a[0], b[0]);
        const y1 = Math.max(a[1], b[1]);
        const x2 = Math.min(a[2], b[2]);
        const y2 = Math.min(a[3], b[3]);
        const iw = Math.max(0, x2 - x1);
        const ih = Math.max(0, y2 - y1);
        const inter = iw * ih;
        const bA = (b[2] - b[0]) * (b[3] - b[1]);
        const iou = inter / (aA + bA - inter + 1e-9);
        if (iou > iouThresh) used[j] = true;
      }
    }
  }
  return kept;
}

async function runOcrTags(grayCanvas, detections) {
  if (!window.Tesseract) {
    log('[aviso] Tesseract.js indisponível — pulando OCR');
    return;
  }
  log(`[ocr] processando ${detections.length} regiões...`);
  const worker = await Tesseract.createWorker('eng', 1, {
    logger: () => {},
  });
  await worker.setParameters({
    tessedit_char_whitelist:
      'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-/',
    tessedit_pageseg_mode: '6',
  });
  const tagRe = /[A-Z0-9][A-Z0-9\-/]*/g;
  for (let i = 0; i < detections.length; i++) {
    const d = detections[i];
    const pad = Math.max(2, Math.floor(0.06 * Math.min(d.w, d.h)));
    const sx = Math.max(0, d.x + pad);
    const sy = Math.max(0, d.y + pad);
    const sw = Math.max(1, d.w - 2 * pad);
    const sh = Math.max(1, d.h - 2 * pad);
    if (sw < 8 || sh < 8) { d.tag = ''; continue; }
    const c = document.createElement('canvas');
    c.width = sw * 3; c.height = sh * 3;
    const ctx = c.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(grayCanvas, sx, sy, sw, sh, 0, 0, c.width, c.height);
    try {
      const { data } = await worker.recognize(c);
      const tokens = (data.text.toUpperCase().match(tagRe) || [])
        .filter(t => /[A-Z0-9]/.test(t));
      d.tag = tokens.join(' ');
    } catch (e) {
      d.tag = '';
    }
    if ((i + 1) % 10 === 0 || i === detections.length - 1) {
      setProgress(70 + 25 * (i + 1) / detections.length);
      log(`  [ocr] ${i + 1}/${detections.length}`);
    }
  }
  await worker.terminate();
}

function annotate(srcCanvas, detections, classes) {
  CANVAS.width = srcCanvas.width;
  CANVAS.height = srcCanvas.height;
  CTX.drawImage(srcCanvas, 0, 0);
  CTX.lineWidth = 2;
  CTX.font = '14px ui-monospace, monospace';
  for (const d of detections) {
    const color = COLORS[classes.indexOf(d.category) % COLORS.length];
    CTX.strokeStyle = color;
    CTX.strokeRect(d.x, d.y, d.w, d.h);
    const label = d.tag ? `${d.category} [${d.tag}]`
                        : `${d.category} ${d.score.toFixed(2)}`;
    const tw = CTX.measureText(label).width;
    CTX.fillStyle = color;
    CTX.fillRect(d.x, d.y - 18, tw + 8, 18);
    CTX.fillStyle = '#fff';
    CTX.fillText(label, d.x + 4, d.y - 4);
  }
}

function showCounts(detections, classes) {
  const counts = {};
  for (const c of classes) counts[c] = 0;
  for (const d of detections) counts[d.category] = (counts[d.category] || 0) + 1;
  const html = [`<strong>${detections.length} detecções</strong>`];
  for (const [c, n] of Object.entries(counts)) {
    if (n > 0) html.push(`<span class="badge">${c}: ${n}</span>`);
  }
  COUNTS.innerHTML = html.join(' ');
}

function downloadBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 1000);
}

function csvEscape(v) {
  if (v == null) return '';
  const s = String(v);
  if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
  return s;
}

function detectionsToCsv(detections, pdfName) {
  const header = ['pdf', 'page', 'category', 'tag',
                  'x', 'y', 'w', 'h', 'score'];
  const rows = [header.join(',')];
  for (const d of detections) {
    rows.push([pdfName, d.page, d.category, d.tag || '',
               d.x, d.y, d.w, d.h, d.score.toFixed(4)]
              .map(csvEscape).join(','));
  }
  return rows.join('\r\n');
}

CFG.device.addEventListener('change', async () => {
  CFG.runBtn.disabled = true;
  try {
    await ensureSession(CFG.device.value);
  } catch (e) {
    log('[erro] troca de provider falhou: ' + e.message);
  } finally {
    CFG.runBtn.disabled = false;
  }
});

CFG.runBtn.addEventListener('click', async () => {
  const file = CFG.pdfInput.files[0];
  if (!file) { alert('Selecione um PDF'); return; }
  CFG.runBtn.disabled = true;
  RESULTS.hidden = true;
  setProgress(0);
  MSG.textContent = '';
  try {
    await ensureSession(CFG.device.value);
    const dpi = parseInt(CFG.dpi.value, 10);
    const pageNum = parseInt(CFG.pageNum.value, 10);
    const conf = parseFloat(CFG.conf.value);
    const imgSize = metadata.img_size;
    const overlap = metadata.tile_overlap || 0.3;
    const classes = metadata.classes;

    log(`[render] ${file.name} pag ${pageNum} a ${dpi} dpi...`);
    setProgress(5);
    const { canvas: pageCanvas, page, viewport } =
      await loadPdfPage(file, pageNum, dpi);
    log(`        ${pageCanvas.width}x${pageCanvas.height}px`);
    setProgress(12);

    let textItems = [];
    try {
      textItems = await extractPdfTextItems(page, viewport);
      log(`[pdf-text] ${textItems.length} blocos de texto embutidos no PDF`);
    } catch (e) {
      log('[aviso] falha ao extrair texto do PDF: ' + e.message);
    }
    setProgress(15);

    log('[preprocess] CLAHE + Otsu...');
    const bwCanvas = preprocessCanvas(pageCanvas);
    setProgress(25);

    const { xs, ys } = tilePositions(
      bwCanvas.width, bwCanvas.height, imgSize, overlap);
    const total = xs.length * ys.length;
    log(`[tile] ${total} tiles ${imgSize}x${imgSize} (overlap ${overlap})`);

    const allBoxes = [];
    let done = 0;
    for (const y of ys) {
      for (const x of xs) {
        const tensor = tileToTensor(bwCanvas, x, y, imgSize);
        const feeds = {}; feeds[session.inputNames[0]] = tensor;
        const out = await session.run(feeds);
        const outT = out[session.outputNames[0]];
        const local = decodeYoloOutput(outT, conf, classes.length, imgSize);
        for (const b of local) {
          allBoxes.push([b[0] + x, b[1] + y,
                         b[2] + x, b[3] + y, b[4], b[5]]);
        }
        done++;
        if (done % 20 === 0 || done === total) {
          setProgress(25 + 35 * done / total);
          log(`     tile ${done}/${total} | hits=${allBoxes.length}`);
        }
      }
    }
    log(`[nms] ${allBoxes.length} pre-NMS hits`);
    setProgress(65);

    const kept = nms(allBoxes, 0.4);
    let detections = kept.map(b => ({
      page: pageNum,
      category: classes[b[5]] || `cls${b[5]}`,
      tag: '',
      x: Math.round(b[0]),
      y: Math.round(b[1]),
      w: Math.round(b[2] - b[0]),
      h: Math.round(b[3] - b[1]),
      score: b[4],
    }));
    log(`     ${detections.length} pos-NMS`);

    // Filtro de tamanho minimo (descarta caixas muito menores que a media)
    const minRatio = parseFloat(CFG.minSize.value) || 0;
    if (minRatio > 0 && detections.length > 0) {
      const areas = detections.map(d => d.w * d.h);
      const meanArea = areas.reduce((a, b) => a + b, 0) / areas.length;
      const threshold = meanArea * minRatio;
      const before = detections.length;
      detections = detections.filter(d => d.w * d.h >= threshold);
      const dropped = before - detections.length;
      if (dropped) {
        log(`[size] descartadas ${dropped} de ${before} ` +
            `(area < ${(minRatio * 100).toFixed(0)}% da media ` +
            `= ${Math.round(meanArea)} px²)`);
      }
    }
    setProgress(70);

    // 1) Tenta resolver tags via texto embutido no PDF (mais confiavel)
    let nFromPdf = 0;
    if (textItems.length && detections.length) {
      for (const d of detections) {
        const txt = findTextInBox(textItems, d);
        if (txt) { d.tag = txt; nFromPdf++; }
      }
      log(`[pdf-text] ${nFromPdf}/${detections.length} tags resolvidas via PDF`);
    }
    // 2) Para o que sobrou sem tag, roda OCR (se habilitado)
    if (CFG.ocr.checked) {
      const remaining = detections.filter(d => !d.tag);
      if (remaining.length) {
        log(`[ocr] ${remaining.length} regioes sem texto embutido — rodando OCR`);
        await runOcrTags(pageCanvas, remaining);
      } else if (detections.length) {
        log('[ocr] nada para fazer — todas as tags vieram do PDF');
      }
    }
    setProgress(95);

    annotate(pageCanvas, detections, classes);
    showCounts(detections, classes);
    lastResult = { detections, pdfName: file.name, pageNum };
    RESULTS.hidden = false;
    setProgress(100);
    log(`[ok] ${detections.length} detecções concluídas`);
    // Auto-fit ao tamanho do canvas-wrap depois que terminou
    requestAnimationFrame(() => fitZoom());
  } catch (e) {
    console.error(e);
    log('[erro] ' + (e.message || e));
  } finally {
    CFG.runBtn.disabled = false;
  }
});

document.getElementById('dl-png').addEventListener('click', () => {
  if (!lastResult) return;
  CANVAS.toBlob(blob => {
    const base = lastResult.pdfName.replace(/\.pdf$/i, '');
    downloadBlob(blob, `${base}_pag${lastResult.pageNum}_anotada.png`);
  }, 'image/png');
});

document.getElementById('dl-json').addEventListener('click', () => {
  if (!lastResult) return;
  const payload = {
    pdf: lastResult.pdfName,
    page: lastResult.pageNum,
    classes: metadata.classes,
    detections: lastResult.detections,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)],
                        { type: 'application/json' });
  const base = lastResult.pdfName.replace(/\.pdf$/i, '');
  downloadBlob(blob, `${base}_pag${lastResult.pageNum}_deteccoes.json`);
});

document.getElementById('dl-csv').addEventListener('click', () => {
  if (!lastResult) return;
  const csv = detectionsToCsv(lastResult.detections, lastResult.pdfName);
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
  const base = lastResult.pdfName.replace(/\.pdf$/i, '');
  downloadBlob(blob, `${base}_pag${lastResult.pageNum}_deteccoes.csv`);
});

// ---------------------------------------------------------------------------
// Zoom e pan no canvas
// ---------------------------------------------------------------------------

const WRAP = document.getElementById('canvas-wrap');
const ZOOM_LBL = document.getElementById('zoom-label');

function applyZoom() {
  if (!CANVAS.width || !CANVAS.height) return;
  CANVAS.style.width = (CANVAS.width * zoom) + 'px';
  CANVAS.style.height = (CANVAS.height * zoom) + 'px';
  ZOOM_LBL.textContent = `${Math.round(zoom * 100)}%`;
}

function fitZoom() {
  if (!CANVAS.width || !CANVAS.height) return;
  const padding = 8;
  const zw = (WRAP.clientWidth - padding) / CANVAS.width;
  const zh = (WRAP.clientHeight - padding) / CANVAS.height;
  zoom = Math.min(zw, zh, 1);
  if (zoom < ZOOM_MIN) zoom = ZOOM_MIN;
  applyZoom();
  WRAP.scrollLeft = 0; WRAP.scrollTop = 0;
}

function zoomAt(factor, cx, cy) {
  /* cx,cy = coord viewport relativa ao WRAP */
  const sx = WRAP.scrollLeft, sy = WRAP.scrollTop;
  const px = (cx + sx) / zoom;
  const py = (cy + sy) / zoom;
  zoom = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, zoom * factor));
  applyZoom();
  WRAP.scrollLeft = px * zoom - cx;
  WRAP.scrollTop = py * zoom - cy;
}

WRAP.addEventListener('wheel', (e) => {
  if (!CANVAS.width) return;
  e.preventDefault();
  const rect = WRAP.getBoundingClientRect();
  const cx = e.clientX - rect.left;
  const cy = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  zoomAt(factor, cx, cy);
}, { passive: false });

document.getElementById('zoom-in').addEventListener('click', () => {
  zoomAt(1.25, WRAP.clientWidth / 2, WRAP.clientHeight / 2);
});
document.getElementById('zoom-out').addEventListener('click', () => {
  zoomAt(1 / 1.25, WRAP.clientWidth / 2, WRAP.clientHeight / 2);
});
document.getElementById('zoom-fit').addEventListener('click', fitZoom);
document.getElementById('zoom-100').addEventListener('click', () => {
  zoom = 1.0;
  applyZoom();
});

// Pan com botao esquerdo
let panning = false, panStart = null;
WRAP.addEventListener('mousedown', (e) => {
  if (e.button !== 0) return;
  panning = true;
  panStart = {
    x: e.clientX, y: e.clientY,
    sx: WRAP.scrollLeft, sy: WRAP.scrollTop,
  };
  WRAP.classList.add('panning');
  e.preventDefault();
});
window.addEventListener('mousemove', (e) => {
  if (!panning) return;
  WRAP.scrollLeft = panStart.sx - (e.clientX - panStart.x);
  WRAP.scrollTop = panStart.sy - (e.clientY - panStart.y);
});
window.addEventListener('mouseup', () => {
  panning = false;
  WRAP.classList.remove('panning');
});

// Atalhos +/-/0/F (so quando o foco nao esta num input)
window.addEventListener('keydown', (e) => {
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
  if (e.key === '+' || e.key === '=') {
    zoomAt(1.25, WRAP.clientWidth / 2, WRAP.clientHeight / 2);
  } else if (e.key === '-' || e.key === '_') {
    zoomAt(1 / 1.25, WRAP.clientWidth / 2, WRAP.clientHeight / 2);
  } else if (e.key === '0') {
    zoom = 1.0; applyZoom();
  } else if (e.key === 'f' || e.key === 'F') {
    fitZoom();
  } else { return; }
  e.preventDefault();
});

window.addEventListener('load', init);
