// =============== DOM Helpers ===============
const $ = (id) => document.getElementById(id);

function log(msg){
  const box = $("log");
  box.textContent += msg + "\n";
  box.scrollTop = box.scrollHeight;
}

function clearLog(){ $("log").textContent = ""; }

// =============== CSV Parse ===============
// - Auto-detects and skips header row (any non-numeric cell = header)
// - Ignores empty lines
// - Trims whitespace
// - Skips non-numeric rows with a warning instead of crashing
// =============== CSV Parse (FIXED & ROBUST) ===============
// =============== CSV Parse (AUTO ENCODING FIX) ===============
function parseCSV(text){

  const rows = text.replace(/\r/g,'')
                   .split('\n')
                   .filter(r => r.trim());

  if(rows.length < 2)
    throw new Error("CSV must contain data.");

  const first = rows[0].split(',').map(v=>v.trim());
  const hasHeader = first.some(v => isNaN(Number(v)));

  const startIndex = hasHeader ? 1 : 0;
  const headers = hasHeader ? first : null;

  // ---- PASS 1: read raw ----
  const raw = rows.slice(startIndex)
                  .map(r => r.split(',').map(v=>v.trim()));

  const nCols = raw[0].length;

  // encoder per column
  const encoders = Array.from({length:nCols}, () => new Map());

  function encode(val, col){

    // try number
    const num = Number(val);
    if(!Number.isNaN(num)) return num;

    // try date
    const t = Date.parse(val);
    if(!Number.isNaN(t)) return t;

    // categorical encoding
    const map = encoders[col];
    if(!map.has(val)){
      map.set(val, map.size);
    }
    return map.get(val);
  }

  // ---- PASS 2: convert ----
  const data = [];
  const rawRows = [];

  raw.forEach((row,i)=>{
    if(row.length !== nCols) return;

    const nums = row.map((v,c)=>encode(v,c));

    if(nums.some(v => Number.isNaN(v))) return;

    data.push(nums);
    rawRows.push(row);
  });

  if(data.length === 0)
    throw new Error("CSV contains no usable rows.");

  log(`Auto-encoded categorical columns.`);
  return { data, headers, rawRows };
}

// =============== Min-Max Scaling ===============
function minMaxFit(X){
  const n = X[0].length;
  const minv = Array(n).fill(+Infinity);
  const maxv = Array(n).fill(-Infinity);
  for(const row of X){
    for(let j = 0; j < n; j++){
      minv[j] = Math.min(minv[j], row[j]);
      maxv[j] = Math.max(maxv[j], row[j]);
    }
  }
  return { minv, maxv };
}

function minMaxTransform(X, scaler){
  const { minv, maxv } = scaler;
  return X.map(row => row.map((v, j) => {
    const mn = minv[j], mx = maxv[j];
    return (mx === mn) ? 0 : (v - mn) / (mx - mn);
  }));
}

// =============== Dataset Preview Table ===============
function renderDatasetPreview({ data, headers, rawRows }){
  const previewEl = $("datasetPreview");
  const panel     = $("previewPanel");
  if(!previewEl || !panel) return;

  const numCols    = data[0].length;
  const colLabels  = headers
    ? headers
    : [...Array(numCols - 1).keys()].map(i => `x${i + 1}`).concat(['y']);

  const displayRows = rawRows.slice(0, 10);

  let html = `<div class="preview-table-wrap"><table class="preview-table"><thead><tr>`;
  colLabels.forEach((h, i) => {
    html += `<th class="${i === numCols - 1 ? 'col-label' : ''}">${h}</th>`;
  });
  html += `</tr></thead><tbody>`;

  displayRows.forEach(row => {
    html += `<tr>`;
    row.forEach((val, i) => {
      html += `<td class="${i === numCols - 1 ? 'col-label' : ''}">${val}</td>`;
    });
    html += `</tr>`;
  });

  html += `</tbody></table></div>`;
  if(rawRows.length > 10){
    html += `<div class="preview-more">Showing first 10 of ${rawRows.length} rows</div>`;
  }

  previewEl.innerHTML = html;
  panel.style.display = '';
}

// =============== State ===============
let rawData = null;
let Xraw = null, yraw = null;
let Xnorm = null;
let scaler = null;
let nIn = null;
let model = null;

// =============== Build TF.js model ===============
function buildModel({ nIn, hidden, activation, task, lr }){
  const m = tf.sequential();

  // Hidden layer
  m.add(tf.layers.dense({ inputShape: [nIn], units: hidden, activation }));

  // Output: sigmoid for binary classification, linear for regression
  m.add(tf.layers.dense({
    units: 1,
    activation: task === "binary" ? "sigmoid" : "linear"
  }));

  const optimizer = tf.train.adam(lr);
  const loss = task === "binary" ? "binaryCrossentropy" : "meanSquaredError";
  m.compile({ optimizer, loss, metrics: task === "binary" ? ["accuracy"] : [] });

  return m;
}

// =============== Weight Editor helpers ===============
async function dumpWeights(){
  if(!model) throw new Error("Build a model first.");
  const [layer1, layer2] = model.layers;

  const [W1, b1] = layer1.getWeights(); // [nIn, hidden], [hidden]
  const [W2, b2] = layer2.getWeights(); // [hidden, 1],   [1]

  const W1arr = await W1.array();
  const b1arr = await b1.array();
  const W2arr = await W2.array();
  const b2arr = await b2.array();

  // TF stores W1 as [nIn][hidden]; transpose for display as [hidden][nIn]
  const hidden = b1arr.length;
  const lines  = ["W1:"];
  for(let h = 0; h < hidden; h++){
    const row = [];
    for(let j = 0; j < nIn; j++) row.push(Number(W1arr[j][h]).toFixed(6));
    lines.push(row.join(","));
  }
  lines.push("b1:", b1arr.map(v => Number(v).toFixed(6)).join(","));
  lines.push("W2:", W2arr.map(r => Number(r[0]).toFixed(6)).join(","));
  lines.push("b2:", Number(b2arr[0]).toFixed(6));

  return lines.join("\n");
}

function parseWeightsText(text, nIn, hidden){
  const lines = text.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  const find  = name => lines.findIndex(l => l.toLowerCase() === name.toLowerCase() + ":");

  const iW1 = find("W1"), ib1 = find("b1"), iW2 = find("W2"), ib2 = find("b2");
  if([iW1, ib1, iW2, ib2].some(i => i < 0))
    throw new Error("Format must include W1:, b1:, W2:, b2: sections");

  const W1Lines = lines.slice(iW1 + 1, iW1 + 1 + hidden);
  if(W1Lines.length !== hidden) throw new Error("W1 row count does not match hidden units");

  const W1_display = W1Lines.map(line => {
    const vals = line.split(",").map(v => Number(v.trim())).filter(v => !isNaN(v));
    if(vals.length !== nIn) throw new Error("Each W1 row must have n_in values");
    return vals;
  });

  const b1 = lines[ib1 + 1].split(",").map(v => Number(v.trim())).filter(v => !isNaN(v));
  if(b1.length !== hidden) throw new Error("b1 must have 'hidden' values");

  const W2 = lines[iW2 + 1].split(",").map(v => Number(v.trim())).filter(v => !isNaN(v));
  if(W2.length !== hidden) throw new Error("W2 must have 'hidden' values");

  const b2 = Number(lines[ib2 + 1]);
  if(isNaN(b2)) throw new Error("b2 must be a number");

  // Transpose W1_display [hidden][nIn] → TF shape [nIn][hidden]
  const W1_tf = Array.from({ length: nIn  }, (_, j) =>
    Array.from({ length: hidden }, (_, h) => W1_display[h][j])
  );
  const W2_tf = W2.map(v => [v]);

  return { W1_tf, b1, W2_tf, b2 };
}

function applyWeightsFromText(text){
  if(!model) throw new Error("Build a model first.");
  const hidden = Number($("hidden").value);
  const parsed = parseWeightsText(text, nIn, hidden);

  const [layer1, layer2] = model.layers;

  const W1 = tf.tensor2d(parsed.W1_tf, [nIn, hidden]);
  const b1 = tf.tensor1d(parsed.b1, "float32");
  const W2 = tf.tensor2d(parsed.W2_tf, [hidden, 1]);
  const b2 = tf.tensor1d([parsed.b2], "float32");

  layer1.setWeights([W1, b1]);
  layer2.setWeights([W2, b2]);

  W1.dispose(); b1.dispose(); W2.dispose(); b2.dispose();
}

// =============== Events ===============
$("btnResetLog").addEventListener("click", clearLog);

$("fileInput").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if(!file) return;

  try {
    $("fileInfo").textContent = file.name;

    const text   = await file.text();
    const parsed = parseCSV(text);

    rawData = parsed.data;
    Xraw    = rawData.map(r => r.slice(0, -1));
    yraw    = rawData.map(r => r[r.length - 1]);
    nIn     = Xraw[0].length;

    // Normalize features to [0, 1]
    scaler = minMaxFit(Xraw);
    Xnorm  = minMaxTransform(Xraw, scaler);

    // Update meta badges
    $("metaRows").textContent = String(rawData.length);
    $("metaNIn").textContent  = String(nIn);
    $("datasetMeta").style.display = '';

    // Update preview panel stats
    const prevRows     = $("prevRows");
    const prevFeatures = $("prevFeatures");
    const prevTarget   = $("prevTarget");
    if(prevRows)     prevRows.textContent     = rawData.length;
    if(prevFeatures) prevFeatures.textContent = nIn;
    if(prevTarget)   prevTarget.textContent   = 'col ' + (nIn + 1);

    log(`Loaded: rows=${rawData.length}, features=${nIn}`);
    log("Min-Max normalization applied to X.");

    // Render preview table and show panel
    renderDatasetPreview(parsed);

  } catch(err) {
    log("CSV Error: " + (err.message || String(err)));
    console.error(err);
  }
});

$("btnBuild").addEventListener("click", async () => {
  if(!Xnorm){ log("Load a CSV file first."); return; }

  const task       = $("task").value;
  const hidden     = Number($("hidden").value);
  const activation = $("activation").value;
  const lr         = Number($("lr").value);

  if(model){ model.dispose(); model = null; }

  model = buildModel({ nIn, hidden, activation, task, lr });
  log(`Model built: n_in=${nIn}, hidden=${hidden}, act=${activation}, task=${task}, lr=${lr}`);

  const wtxt = await dumpWeights();
  $("weightsText").value = wtxt;
});

$("btnDumpWeights").addEventListener("click", async () => {
  try{
    $("weightsText").value = await dumpWeights();
    log("Weights pulled from model.");
  }catch(err){
    log("Error: " + (err.message || String(err)));
    console.error(err);
  }
});

$("btnApplyWeights").addEventListener("click", () => {
  try{
    applyWeightsFromText($("weightsText").value);
    log("Weights applied to model.");
  }catch(err){
    log("Error: " + (err.message || String(err)));
    console.error(err);
  }
});

$("btnTrain").addEventListener("click", async () => {
  if(!model || !Xnorm){ log("Load data and build a model before training."); return; }

  const task   = $("task").value;
  const epochs = Number($("epochs").value);

  const xs = tf.tensor2d(Xnorm, [Xnorm.length, nIn], "float32");
  const ys = tf.tensor2d(yraw,  [yraw.length,  1],   "float32");

  log(`Starting training: epochs=${epochs}`);

  await model.fit(xs, ys, {
    epochs,
    shuffle: true,
    callbacks: {
      onEpochEnd: async (epoch, logs) => {
        if(task === "binary" && typeof logs.acc === "number"){
          log(`Epoch ${epoch+1}/${epochs} | loss=${logs.loss.toFixed(6)} | acc=${logs.acc.toFixed(4)}`);
        } else {
          log(`Epoch ${epoch+1}/${epochs} | loss=${logs.loss.toFixed(6)}`);
        }
        // Yield every epoch so the UI stays responsive
        await tf.nextFrame();
      }
    }
  });

  xs.dispose();
  ys.dispose();

  log("Training complete.");

  const wtxt = await dumpWeights();
  $("weightsText").value = wtxt;
});

$("btnPredict").addEventListener("click", async () => {
  try{
    if(!model || !scaler){ log("Build a model before running inference."); return; }

    const raw = $("predictInput").value.trim();
    if(!raw){ log("Enter input values, e.g. 22,9000,1,1"); return; }

    const vals = raw.split(",").map(s => parseFloat(s.trim()));
    if(vals.some(v => isNaN(v)))  { log("All input values must be numeric."); return; }
    if(vals.length !== nIn)        { log(`Expected ${nIn} values, got ${vals.length}.`); return; }

    const xNorm   = minMaxTransform([vals], scaler)[0];
    const xTensor = tf.tensor2d([xNorm], [1, nIn], "float32");
    const pred    = model.predict(xTensor);
    const yhat    = (await pred.data())[0];

    xTensor.dispose();
    pred.dispose();

    const task = $("task").value;

    if(task === "binary"){
      const cls = yhat >= 0.5 ? 1 : 0;
      $("result").innerHTML = `<span class="muted">Prediction:</span> <b>${yhat.toFixed(4)} → class ${cls}</b>`;
      log(`Predict: input=${JSON.stringify(vals)} | norm=${xNorm.map(v=>v.toFixed(3))} | yhat=${yhat.toFixed(4)} | class=${cls}`);
    } else {
      $("result").innerHTML = `<span class="muted">Prediction:</span> <b>${yhat.toFixed(4)}</b>`;
      log(`Predict: input=${JSON.stringify(vals)} | norm=${xNorm.map(v=>v.toFixed(3))} | yhat=${yhat.toFixed(4)}`);
    }

  } catch(err){
    log("Prediction error: " + (err.message || String(err)));
    console.error(err);
  }
});