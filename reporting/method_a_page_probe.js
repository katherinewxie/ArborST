// Async browser check of the complete geometry walkthrough, field registration and donor plot.
const ma = key => document.getElementById("ma-" + key);
const checkA = (ok, note) => { if (!ok) throw new Error("Method A: " + note); };
const untilA = async (test, note) => {
  for (let i = 0; i < 250; ++i) {
    if (test()) return;
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  throw new Error("Method A timeout at " + note);
};
const chooseA = (id, value) => {
  const el = ma(id);
  el.value = value;
  checkA(el.value === value, "missing " + id + " option " + value);
  el.dispatchEvent(new Event("change", {bubbles:true}));
};
const pressA = (key, value) => {
  const button = document.querySelector('[data-' + key + '="' + value + '"]');
  button.click();
  checkA(button.getAttribute("aria-pressed") === "true" &&
    document.querySelectorAll('[data-' + key + '][aria-pressed="true"]').length === 1, key + " " + value);
};
const {scenes:scenesA, metrics:metricsA} = JSON.parse(ma("data").textContent);
const imagesA = ["protein","dapi","A","L"].map(k => [k,ma("img-" + k)]);
const decodeA = async () => {
  await untilA(() => imagesA.every(([,im]) => im.complete && im.currentSrc === im.src), "new image sources");
  await Promise.all(imagesA.map(([,im]) => im.decode()));
};
const logA = {cutouts:0, gapStates:0, inspectedPairs:0, tissueViews:0, imagePlanes:0, plottedDonorScores:0};
const reasonsA = new Set();
checkA(ma("case").value === "BK27_d1" && ma("outline").checked, "initial example");
checkA(ma("map-cap").textContent.includes("139 µm²"), "candidate lumen in initial map");
for (const [name,s] of Object.entries(scenesA)) {
  chooseA("case", name);
  checkA(ma("region").value === name && ma("origin").textContent.includes(name), "linked example " + name);
  await decodeA();
  const cells = ma("cells").querySelectorAll("polygon.ma-cell").length;
  checkA(cells >= 2 && ma("cells").querySelectorAll("text").length === cells, "numbered cells");
  checkA(ma("tests").querySelectorAll(".ma-axis").length === cells, "long axes");
  for (const [gap,r] of Object.entries(s.states)) {
    pressA("gap",gap);
    for (const k of ["cells","tests","map"]) {
      const panel = ma(k);
      checkA(panel.getBoundingClientRect().width > 100 && panel.viewBox.baseVal.width === s.width &&
        panel.viewBox.baseVal.height === s.height && Math.abs(panel.querySelector(".ma-ruler").getTotalLength() - 5) < .005,
        k + " geometry grid " + name);
    }
    for (const [key,cls] of [["cell_evidence","sampled"],["inferred","added"],["lumen","space"]]) {
      const layer = ma("map").querySelector(".ma-" + cls);
      checkA(layer.getAttribute("d") === r.paths[key] &&
        (r.areas[key] === 0 || layer.getBBox().width > 0), key + " pixel layer");
    }
    checkA(ma("map-cap").textContent.includes(r.areas.inferred + " µm² of inferred wall") &&
      ma("map-cap").textContent.includes(r.areas.lumen + " µm² of candidate lumen"), "map areas");
    checkA(ma("pair").options.length === r.edges.length, "edge count");
    for (const edge of r.edges) {
      chooseA("pair",edge.pair);
      const active = ma("tests").querySelector(".ma-selected");
      checkA(active.dataset.decision === edge.code && active.querySelector(".ma-chord"), "chosen pair");
      checkA(Boolean(active.querySelector(".ma-cross")) === !["distance","accepted"].includes(edge.code),
        "rejected edge");
      checkA(Boolean(active.querySelector(".ma-strip")) === (edge.code !== "distance"), "tested strip");
      checkA(ma("outcome").textContent.includes(edge.pair + " · " + edge.gap.toFixed(2) + " µm") &&
        ma("reason").textContent.length > 25, "decision text");
      reasonsA.add(edge.code);
      ++logA.inspectedPairs;
    }
    ++logA.gapStates;
  }
  checkA(ma("field").textContent.includes(s.section) && ma("field").textContent.includes(s.dice.toFixed(3)),
    "whole field score");
  checkA(ma("box-reading").textContent === s.observation, "example-specific interpretation");
  for (const span of [320,80]) {
    pressA("width",span);
    for (const [key,im] of imagesA) {
      checkA(im.src === s.images[key] && im.naturalWidth === 640 && im.naturalHeight === 640, key + " plane");
      const frame = im.parentElement, bounds = frame.getBoundingClientRect();
      const box = frame.querySelector(".ma-box").getBoundingClientRect(), image = im.getBoundingClientRect();
      const bar = frame.querySelector(".ma-bar").getBoundingClientRect().width;
      checkA(bounds.width > 75 && Math.abs(320 * bounds.width / image.width - span) < .1, "tissue span");
      checkA(Math.abs(320 * (box.left - image.left) / image.width - s.x) < .15 &&
        Math.abs(320 * (box.top - image.top) / image.height - s.y) < .15 &&
        Math.abs(320 * box.width / image.width - s.width) < .15 &&
        Math.abs(320 * box.height / image.height - s.height) < .15, "registered crop " + name);
      checkA(Math.abs(bar * span / bounds.width - (span === 80 ? 10 : 50)) < .15, "tissue scale");
    }
    ++logA.tissueViews;
  }
  checkA(ma("trace").querySelectorAll(".ma-cell").length === cells, "DAPI registration");
  ma("outline").click();
  checkA(!ma("trace").children.length, "hide DAPI traces");
  ma("outline").click();
  logA.imagePlanes += imagesA.length;
  ++logA.cutouts;
}
checkA(logA.cutouts === 5 && logA.gapStates === 15 && logA.inspectedPairs === 24, "walkthrough coverage");
logA.decisions = [...reasonsA].sort();
checkA(logA.decisions.join() === "accepted,cost_exceeded,distance,nuclear_obstruction,parallel_vessel_bridge",
  "decision coverage");
chooseA("region","BK27_d1");
checkA(ma("case").value === "BK27_d1" && ma("pair").selectedIndex === 0, "return from tissue to geometry");
await decodeA();
const plotA = ma("plot");
for (const [key,metric] of Object.entries(metricsA)) {
  chooseA("metric",key);
  await untilA(() => plotA.dataset.metric === key && plotA.data?.length === 10, "plot " + key);
  checkA(plotA.querySelectorAll(".scatterlayer .point").length === 30, "donor and mean markers");
  for (const line of plotA.data) {
    const avg = line.name === "Donor mean";
    checkA(line.x.join() === "2,4,8" &&
      line.y.join() === (avg ? metric.means : metric.values[line.name]).join(), "donor score series");
    if (!avg) logA.plottedDonorScores += line.y.length;
  }
  checkA(metric.means.every(x => ma("summary").textContent.includes(x.toFixed(3))), "mean caption");
}
checkA(logA.plottedDonorScores === 108, "donor coverage");
chooseA("metric","wall_dice");
await untilA(() => plotA.dataset.metric === "wall_dice", "reset plot");
Plotly.Fx.hover(plotA,[{curveNumber:9,pointNumber:1}]);
await untilA(() => plotA.querySelector(".hoverlayer .hovertext"), "hover");
Plotly.Fx.unhover(plotA);
checkA(document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1, "page overflow");
return logA;
