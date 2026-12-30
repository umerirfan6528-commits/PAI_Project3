"use strict";
const byId = id => document.getElementById(id);
const model = window.REEL_MODEL;
const vocab = new Map(model?.terms.map((term, index) => [term, index]));
const examples = [
  "The acting is superb and the story is beautifully told. Funny, moving and full of surprises, this is one of the best films of the year.",
  "The cast is good and a few scenes are funny. But the story feels familiar, and the last half is too long and predictable.",
  "The story is boring, the dialogue is awful and the acting is terrible. It’s a complete waste of time and one of the worst movies I’ve seen."
];

// Match the English text cleaner in data.py.
function tokenize(text) {
  const decoder = document.createElement("textarea");
  const clean = text.toLowerCase().replace(/&(?:#[0-9]+|#x[0-9a-f]+|[a-z0-9]+);/g, entity => {
    decoder.innerHTML = entity;
    return decoder.value;
  }).replace(/’/g, "'")
    .replace(/<[^>]*>|https?:\/\/\S+/g, " ")
    .replace(/\b\d+(?:\.\d+)?\s*(?:\/|out of)\s*(?:5|10)\b/g, " ")
    .replace(/\s+n\s*'t\b|n't\b/g, " not");
  return clean.match(/[a-z]{2,}/g) || [];
}

// The training script exports the word lists from features.py with the weights.
const rules = model?.rules;
const phraseScore = new Map(Object.entries(rules?.opinions || {}));
const negate = new Set(rules?.negate);
const bridge = new Set(rules?.bridge);
const boost = new Set(rules?.boost);
const soften = new Set(rules?.soften);
const filler = new Set(rules?.filler);

function extract(words) {
  const tokens = [], opinions = [];
  for (let i = 0; i < words.length;) {
    let term, size;
    for (size = Math.min(4, words.length - i); size > 0; size--) {
      term = words.slice(i, i + size).join("_");
      if (phraseScore.has(term)) break;
    }
    if (!size) {
      if (!filler.has(words[i])) tokens.push(words[i]);
      i++;
      continue;
    }
    const value = phraseScore.get(term);
    let factor = 1;
    for (let back = i - 1; back >= 0 && back >= i - 4; back--) {
      const previous = words[back];
      if (negate.has(previous)) {
        factor = -0.78;
        term = "neg_" + term;
        break;
      }
      if (!bridge.has(previous)) break;
      if (boost.has(previous)) factor = 1.2;
      if (soften.has(previous)) factor = 0.68;
    }
    tokens.push(term);
    opinions.push(value * factor);
    i += size;
  }
  let pos = 0, neg = 0, bigPos = 0, bigNeg = 0;
  for (const v of opinions) {
    pos += Math.max(v, 0);
    neg += Math.max(-v, 0);
    if (v >= 2.8) bigPos++;
    if (v <= -2.8) bigNeg++;
  }
  const last = opinions.slice(-3);
  const tone = [
    (pos - neg) / (pos + neg + 2),
    (bigPos - bigNeg) / (bigPos + bigNeg + 1),
    Math.tanh(pos / 5), Math.tanh(neg / 5),
    Math.tanh(bigPos / 2), Math.tanh(bigNeg / 2),
    Math.tanh((pos - neg) / Math.sqrt(words.length + 8)),
    Math.tanh(Math.min(pos, neg) / 4),
    last.reduce((a, b) => a + b, 0) / (last.reduce((a, b) => a + Math.abs(b), 0) + 2)
  ];
  return {tokens, tone};
}

// Use the training vocabulary, logarithmic term frequencies and L2 normalization.
function scoreReview(text) {
  const {tokens: words, tone} = extract(tokenize(text));
  const features = new Map();
  function count(term) {
    const i = vocab.get(term);
    if (i !== undefined) features.set(i, (features.get(i) || 0) + 1);
  }
  words.forEach((word, i) => {
    count(word);
    if (i) count(words[i-1] + " " + word);
  });
  if (!features.size && !tone.some(v => v !== 0)) return null;
  let squareSum = 0;
  for (const [i, frequency] of features) {
    const weight = (1 + Math.log(frequency)) * model.idf[i];
    squareSum += weight * weight;
    features.set(i, weight);
  }
  const norm = Math.sqrt(squareSum) || 1;

  // Forward pass through the two saved linear layers. Dropout is off at inference.
  let rating = model.b2;
  for (let j = 0; j < model.b1.length; j++) {
    let activation = model.b1[j];
    for (const [i, weight] of features) activation += model.w1[j][i] * weight / norm;
    for (let k = 0; k < tone.length; k++)
      activation += model.w1[j][model.terms.length + k] * tone[k] * model.tone_scale;
    rating += model.w2[j] * Math.max(0, activation);
  }
  return {rating: Math.max(0, Math.min(10, rating)), features: features.size};
}

function showScore(result) {
  const number = result ? result.rating.toFixed(1) : "–";
  byId("value").textContent = number;
  const star = '<path d="M12 1.4 15.35 8l7.4 1.1-5.36 5.24 1.26 7.35L12 18.2l-6.65 3.49 1.26-7.35L1.25 9.1 8.65 8Z"/>';
  let stars = "";
  for (let i = 0; i < 10; i++) {
    const width = result ? 24 * Math.max(0, Math.min(1, Number(number) - i)) : 0;
    stars += '<svg viewBox="0 0 24 24" fill="#ffffff30">' + star +
      '<svg width="' + width + '" height="24" style="width:' + width + 'px;height:24px;overflow:hidden" fill="currentColor">' + star + '</svg></svg>';
  }
  byId("stars").innerHTML = stars;
  byId("explain").textContent = !result ? "Enter a review to estimate its rating."
    : result.features < 6 ? "Very few terms matched. A longer review may give a better estimate."
    : "On the test set, predictions were off by " + model.report.test.mae.toFixed(2) + " points on average.";
}

function setupPredictor() {
  const review = byId("review");
  const hint = byId("hint");
  const samples = [...document.querySelectorAll("[data-sample]")];
  function change() {
    byId("counter").textContent = review.value.length.toLocaleString("en-US") + " / 25,000";
    hint.textContent = "";
    hint.classList.remove("error");
    review.removeAttribute("aria-invalid");
    samples.forEach((button, i) => {
      const selected = review.value === examples[i];
      button.classList.toggle("selected", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    showScore(null);
  }
  function predict(scroll) {
    const value = review.value.trim();
    const result = value && scoreReview(value);
    if (!result) {
      hint.textContent = value ? "Try more English words from the review." : "Write a review first.";
      hint.classList.add("error");
      review.setAttribute("aria-invalid", "true");
      review.focus();
      return;
    }
    showScore(result);
    byId("value").getAnimations().forEach(animation => animation.cancel());
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches)
      byId("value").animate([{opacity: 0.4}, {opacity: 1}], {duration: 240});
    if (scroll && matchMedia("(max-width:700px)").matches)
      document.querySelector(".stub").scrollIntoView({block: "nearest"});
  }
  function sample(i, scroll) {
    review.value = examples[i];
    change();
    predict(scroll);
  }
  review.oninput = change;
  review.onkeydown = event => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      predict(true);
    }
  };
  byId("clear").onclick = () => { review.value = ""; change(); review.focus(); };
  byId("editor").onsubmit = event => { event.preventDefault(); predict(true); };
  samples.forEach((button, i) => button.onclick = () => sample(i, true));
  sample(0, false);
}

function drawChart(trial) {
  const curve = trial.history;
  const low = Math.floor((Math.min(...curve) - 0.01) * 10) / 10;
  const high = Math.ceil((Math.max(...curve) + 0.01) * 10) / 10;
  const x = i => 44 + i * 348 / Math.max(1, curve.length - 1);
  const y = v => 160 - 142 * (v - low) / (high - low);
  const chart = byId("chart");
  chart.setAttribute("aria-label", "Validation MAE for trial " + trial.trial + " by epoch. Minimum " +
    trial.val_mae.toFixed(4) + " at epoch " + trial.epoch + ".");
  let svg = '<g font-size="12" fill="#656578" text-anchor="middle">';
  for (let i = 0; i <= 4; i++) {
    const value = low + i * (high - low) / 4;
    svg += '<path d="M44 ' + y(value) + 'h348" stroke="#e6e6ee"/><text x="19" y="' + (y(value)+4) + '">' + value.toFixed(2) + '</text>';
  }
  const points = curve.map((v,i) => x(i) + "," + y(v)).join(" ");
  svg += '<polygon points="44,160 ' + points + ' 392,160" fill="#5845d811"/>';
  svg += '<polyline points="' + points + '" stroke="#5541d8" stroke-width="2.6" stroke-linejoin="round" fill="none"/>';
  curve.forEach((v,i) => {
    const best = trial.epoch === i+1;
    if (best) svg += '<path d="M' + x(i) + ' ' + y(v) + 'V160" stroke="#24805d" stroke-dasharray="3 3"/>';
    svg += '<circle cx="' + x(i) + '" cy="' + y(v) + '" r="' + (best ? 6 : 3.8) +
      '" stroke="white" stroke-width="1.6" fill="' + (best ? '#168763' : '#5541d8') +
      '"><title>Epoch ' + (i+1) + ' · MAE ' + v.toFixed(4) + '</title></circle>';
    if (curve.length <= 12 || i % 2 === 0 || i === curve.length - 1)
      svg += '<text x="' + x(i) + '" y="180">' + (i+1) + '</text>';
  });
  chart.innerHTML = svg + '<text x="218" y="205">Epoch</text></g>';
  byId("badge").textContent = "Trial " + trial.trial;
  byId("settings").textContent = trial.hidden + " units · " + trial.learning_rate + " learning rate · " + trial.dropout * 100 + "% dropout";
  byId("chartnote").textContent = "Lowest validation error was " + trial.val_mae.toFixed(4) +
    " at epoch " + trial.epoch + " of " + curve.length + ". " +
    (trial.trial === model.report.winner ? "This checkpoint powers the predictor." : "The green dot marks this trial’s best checkpoint.");
}

function setupExperiments() {
  const r = model.report, sizes = r.sizes;
  const fmt = n => n.toLocaleString("en-US");
  const display = (id, value) => { byId(id).textContent = value; };
  display("total", fmt(sizes.train + sizes.validation + sizes.test));
  display("ntrials", r.trials.length);
  display("mae", r.test.mae.toFixed(2));
  display("metricMAE", r.test.mae.toFixed(3));
  display("rmse", r.test.rmse.toFixed(3));
  display("within", (r.test.within_one * 100).toFixed(1) + "%");
  display("base", r.baseline_mae.toFixed(3));
  display("source", r.source + " · " + fmt(model.terms.length) + " TF-IDF features + " + r.tone_features.length + " tone features · PyTorch neural network");
  display("split", fmt(sizes.train) + " training reviews · " + fmt(sizes.validation) + " validation reviews · " + fmt(sizes.test) + " test reviews");
  display("helpMetric", "Mean absolute error (MAE) measures the average size of a prediction error. On " + fmt(sizes.test) +
    " unseen reviews, it was " + r.test.mae.toFixed(2) + " points. Individual errors can be larger.");
  for (const line of ["Final run  " + r.run_id, "Model  " + r.model_uri, ...r.trials.map(t => "Trial " + t.trial + "  " + t.run_id)]) {
    const p = document.createElement("p"), code = document.createElement("code");
    code.textContent = line;
    p.append(code);
    byId("ids").append(p);
  }
  const tbody = byId("trials");
  for (const t of r.trials) {
    const row = tbody.insertRow(), button = document.createElement("button");
    const won = t.trial === r.winner;
    row.classList.toggle("winner", won);
    button.textContent = String(t.trial).padStart(2, "0") + (won ? " · Best" : "");
    button.className = "trial";
    button.setAttribute("aria-label", "Inspect trial " + t.trial + (won ? ", best model" : ""));
    row.insertCell().append(button);
    for (const v of [t.hidden, t.learning_rate, t.dropout, t.val_mae.toFixed(4)]) row.insertCell().textContent = v;
    row.style.cursor = "pointer";
    row.onclick = event => {
      for (const el of tbody.rows) {
        el.classList.toggle("selectedRow", el === row);
        el.querySelector("button").setAttribute("aria-pressed", String(el === row));
      }
      drawChart(t);
      if (event && matchMedia("(max-width:910px)").matches)
        byId("chart").closest("article").scrollIntoView({block: "nearest"});
    };
  }
  tbody.querySelector(".winner").onclick();
}

function navigate() {
  const experiments = location.hash === "#experiments";
  byId("predict").hidden = experiments;
  byId("experiments").hidden = !experiments;
  for (const [id, active] of [["navPredict", !experiments], ["navExperiments", experiments]]) {
    byId(id).classList.toggle("active", active);
    if (active) byId(id).setAttribute("aria-current", "page");
    else byId(id).removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
}
if (!model) {
  byId("missing").hidden = false;
  byId("predict").hidden = true;
  document.querySelectorAll("button").forEach(b => b.disabled = true);
} else {
  const dialog = byId("about");
  byId("help").onclick = () => dialog.showModal();
  byId("closeHelp").onclick = () => dialog.close();
  byId("navPredict").onclick = () => { location.hash = "predict"; };
  for (const id of ["goExperiment", "see", "navExperiments"])
    byId(id).onclick = () => { dialog.close(); location.hash = "experiments"; navigate(); };
  window.onhashchange = navigate;
  setupExperiments();
  setupPredictor();
  navigate();
}
