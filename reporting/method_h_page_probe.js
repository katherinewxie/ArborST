// Body of an async function in the shared offline browser check.
const mh = id => document.getElementById("mh-" + id);
const mhData = JSON.parse(mh("data").textContent);
const mhCheck = (ok, reason) => { if (!ok) throw Error("Method H — " + reason); };
const mhWait = async (test, label) => {
  for (let i=0; i<250; ++i) {
    if (test()) return;
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  throw Error("Method H timed out waiting for " + label);
};
const mhDecode = async map => {
  // Firefox may still decode the previous image immediately after a source change.
  await mhWait(() => map.complete && map.currentSrc === map.src, "stage map");
  await map.decode();
};
const mhChange = (id, value) => {
  const el = mh(id);
  el.value = String(value);
  mhCheck(el.value === String(value), "missing option " + value);
  el.dispatchEvent(new Event("change", {bubbles:true}));
};
const mhRecord = {stages:0, skipJoins:0, channels:0, overlays:0, fits:0, curves:0, checkpoints:0, plots:0};
const mhNodes = [...document.querySelectorAll(".mh-node")];
const mhKeys = ["input","stem","enc.0","enc.1","enc.2","enc.3","dec.3","dec.2","dec.1","dec.0","out","prot"];
const mhDepths = [6,24,48,96,192,256,192,96,48,24,5,4];
mhCheck(mhNodes.map(n => n.dataset.stage).join() === mhKeys.join(), "forward order");
mhCheck(mh("stage").textContent === "Decoder 3", "starting block");
for (const [i,node] of mhNodes.entries()) {
  const r = mhData.stages[mhKeys[i]];
  mhCheck(r.output[0] === mhDepths[i], "channel count");
  mhCheck(node.scrollWidth <= node.clientWidth+1 && node.scrollHeight <= node.clientHeight+1, "block overflow " + i);
  node.click();
  const map = mh("map");
  await mhDecode(map);
  mhCheck(node.getAttribute("aria-pressed") === "true" &&
          document.querySelectorAll(".mh-node[aria-pressed=true]").length === 1, "stage selection");
  mhCheck(mh("stage").textContent === r.title && mh("explanation").textContent === r.note, "stage text");
  mhCheck(map.src === "data:image/png;base64,"+r.png && map.naturalWidth === Math.min(256,r.output[1]) &&
          map.getBoundingClientRect().width > 90, "stage image " + i);
  if (i >= 6 && i <= 9) {
    const link = document.querySelector(".mh-skip.mh-on");
    const source = mhData.stages[link.dataset.from];
    mhCheck(link.dataset.to === mhKeys[i] && source.output[1] === r.input[1] &&
      source.output[0] + mhDepths[i-1] === r.input[0], "decoder join");
    mhRecord.skipJoins++;
  }
  mhRecord.stages++;
}
mh("next").click();
mhCheck(mh("stage").textContent === "Inputs","next wrap");
mh("prev").click();
mhCheck(mh("stage").textContent === "Auxiliary","previous wrap");
mhNodes[7].dispatchEvent(new KeyboardEvent("keydown", {key:"ArrowRight",bubbles:true}));
mhCheck(mh("stage").textContent === "Decoder 3" && document.activeElement === mhNodes[8], "arrow key");
await mhDecode(mh("map"));
await mh("preview")._ready;
const mhScale = document.querySelector(".mh-scale").getBoundingClientRect().width;
mhCheck(Math.abs(mhScale * 256 / mh("preview").getBoundingClientRect().width - 50) < .1, "50 µm bar");
const mhTiles = [...document.querySelectorAll(".mh-thumbs button")];
const mhRaw = {};
for (const key of ["sheet","H","L"]) {
  const img = new Image();
  img.src = mhData.images[key];
  await img.decode();
  const tmp = document.createElement("canvas");
  tmp.width = img.naturalWidth;
  tmp.height = img.naturalHeight;
  const ctx = tmp.getContext("2d");
  ctx.drawImage(img, 0, 0);
  mhRaw[key] = ctx.getImageData(0,0,tmp.width,tmp.height).data;
}
mhCheck(mhTiles.length === 6, "input count");
for (const [i,button] of mhTiles.entries()) {
  button.click();
  mhCheck(mh("under").textContent === mhData.channels[i][0] && button.getAttribute("aria-pressed") === "true",
          "input label");
  const top = Math.floor(i/3)*520, left = (i%3)*520;
  for (const key of ["none","H","L"]) {
    mhChange("overlay",key);
    const shown = mh("preview").getContext("2d").getImageData(0,0,512,512).data;
    let hits = 0;
    for (let p=0; p<512*512; p+=73) {
      const x = p%512, y = Math.floor(p/512);
      const from = ((top+y)*1552 + left+x)*4;
      const a = mhRaw[key], j = (y*640+x)*4;
      const on = a && (a[j] || a[j+1] || a[j+2]);
      if (on) hits++;
      for (let k=0; k<3; ++k) {
        const raw = mhRaw.sheet[from+k];
        const expected = on ? Math.round((4*a[j+k]+raw)/5) : raw;
        mhCheck(Math.abs(shown[p*4+k]-expected) <= 1,"registered overlay " + key + " channel " + i);
      }
    }
    mhCheck((key === "none") === (hits === 0) && mh("ignore").hidden === (key !== "L"), "mask key");
    mhRecord.overlays++;
  }
  mhRecord.channels++;
}
mhTiles[4].click();
mhChange("overlay","H");
const mhChart = mh("curves");
await mhChart._drawn;
for (const [i,f] of mhData.folds.entries()) {
  mhChange("fold",i);
  await mhChart._drawn;
  mhCheck(mh("split").textContent.includes("Test · "+f.donor) &&
          mh("split").textContent.includes("Validation · "+f.validation) &&
          mh("split").textContent.includes(f.testDice.toFixed(3)), "fold roles");
  mhRecord.fits += f.histories.length;
  for (const metric of ["wall","lumen","vessel","criterion"]) {
    mhChange("metric",metric);
    await mhChart._drawn;
    mhCheck(mhChart.data.length === 3 && mhChart.querySelectorAll(".scatterlayer .js-line").length >= 3, "seed traces");
    mhChart.data.forEach((line,j) => {
      const h = f.histories[j];
      mhCheck(line.name === "Seed "+h.seed && line.x.join() === h.step.join() &&
              line.y.join() === h[metric].join(), "validation values");
      const values = h.wall.map((w,k) => .5*(w+h.vessel[k])+.25*h.lumen[k]);
      const best = values.indexOf(Math.max(...values));
      mhCheck(line.marker.symbol[best] === "diamond" && best === h.best, "checkpoint");
      if (metric === "criterion") mhRecord.checkpoints++;
      mhRecord.curves++;
    });
    mhRecord.plots++;
  }
}
mhChange("fold",4);
await mhChart._drawn;
mhChange("metric","wall");
await mhChart._drawn;
mhCheck(mhRecord.fits === 27 && mhRecord.curves === 108 && mhRecord.checkpoints === 27 &&
        mhRecord.plots === 36, "training coverage");
Plotly.Fx.hover(mhChart, [{curveNumber:0, pointNumber:0}]);
await mhWait(() => mhChart.querySelector(".hoverlayer .hovertext"), "validation hover");
Plotly.Fx.unhover(mhChart);
return mhRecord;
