// Async browser probe. Check the rendered report, not a separate fixture.
const w = id => document.getElementById("w-" + id);
const assertW = (test, label) => { if (!test) throw new Error("A/H comparison: " + label); };
const dataW = JSON.parse(w("data").textContent);
const panesW = [...document.querySelectorAll("#walls .w-window")];
const changeW = (id, value) => {
  const control = w(id);
  control.value = value;
  assertW(control.value === value, "missing " + id + " option " + value);
  control.dispatchEvent(new Event("change", {bubbles:true}));
};
const pauseW = ms => new Promise(resolve => setTimeout(resolve, ms));
const untilW = async (test, label) => {
  for (let i = 0; i < 250; ++i) {
    if (test()) return;
    await pauseW(20);
  }
  throw new Error("A/H browser check timed out at " + label);
};
const closeW = (a,b) => Math.abs(a-b) < 1e-8;
const recW = {fields:0, combinations:0, imagePlanes:0, plottedDonorScores:0, resolutionsUm:[]};
assertW(panesW.length === 4 && dataW.fields.length === 26 && dataW.donors.length === 9, "panel counts");
const firstW = w("field").value;
const mainImagesW = panesW.map(p => p.querySelector(".w-image"));
// Firefox can resolve decode() for the previous frame while an image swap is pending.
const decodedW = async images => {
  await untilW(() => images.every(im => im.complete && im.currentSrc === im.src), "current image source");
  await Promise.all(images.map(im => im.decode()));
};
const slidesW = panesW.map(p => p.querySelector(".w-slide"));
const underW = panesW.map(p => p.querySelector(".w-under"));
const boxesW = panesW.map(p => p.querySelector(".w-box"));
const visibleW = e => e.getBoundingClientRect().width > 65 && e.getBoundingClientRect().height > 65;
const checkScaleW = (zoom) => {
  const width = panesW[0].getBoundingClientRect().width;
  const physical = document.querySelector("#walls .w-scale i").getBoundingClientRect().width * 320 / (zoom * width);
  assertW(Math.abs(physical - parseFloat(w("length").textContent)) < .15, "field scale bar");
  const across = Number(w("resolution").value) / zoom;
  assertW(w("span").textContent === (320/zoom) + " µm across · " + across + " × " + across + " px in view",
    "visible width and pixel count");
};
assertW(panesW.every(visibleW), "field panel visibility");
assertW(firstW === "CE4_2" && w("ref").value === "dapi" && w("resolution").value === "640", "default field");
assertW([...w("resolution").options].map(o => Number(o.value)).join() === "640,320,160,80", "resolution options");
assertW([...document.querySelectorAll(".w-title")].slice(2).map(t => t.textContent).join() ===
        "Method A,Method H", "fixed A and H panels");
assertW(dataW.accession === "S-BIAD3788" && dataW.tissue === "human skin", "Steele archive");
assertW(dataW.sideUm === 320 && dataW.widths.join() === "640,320,160,80", "registered field grid");
recW.resolutionsUm = dataW.widths.map(w => 320 / w);
recW.skinSections = new Set(dataW.fields.map(f => f.physical_section)).size;
assertW(recW.skinSections === 13, "Steele skin section coverage");
const layersW = ["protein","dapi","L","A","H","dA","dH"].sort().join();
for (const row of dataW.fields) {
  changeW("field", row.name);
  assertW(row.section.startsWith(row.donor + "-SKI-") && w("location").textContent.includes(row.section)
    && w("location").textContent.includes(row.physical_section), "Steele section " + row.name);
  assertW(Object.keys(row.images).length === dataW.widths.length, "resolution count");
  for (const width of dataW.widths) {
    changeW("resolution", String(width));
    const images = row.images[width];
    assertW(Object.keys(images).sort().join() === layersW, "unexpected image layers");
    checkScaleW(1);
    for (const [view, ref] of [["dapi","dapi"],["protein","L"],["diff","L"],["masks","dapi"]]) {
      changeW("ref", ref);
      changeW("view", view);
      const diff = view === "diff", overlay = view === "dapi" || view === "protein";
      const keys = ["protein",ref,diff ? "dA" : "A",diff ? "dH" : "H"];
      await decodedW([...mainImagesW,...underW.filter(im => !im.hidden)]);
      assertW(mainImagesW.every((im,i) => im.naturalWidth === width && im.naturalHeight === width &&
        im.src === images[keys[i]]), "image grid for " + row.name + "/" + view + "/" + width +
        " received " + mainImagesW.map((im,i) => im.naturalWidth + ":" + (im.src === images[keys[i]])).join());
      assertW(boxesW.every(box => box.hidden === !row.box), "target box on " + row.name);
      assertW(w("mask-key").hidden === diff && w("diff-key").hidden === !diff, "difference legend");
      assertW(underW.every((im,i) => im.hidden === (i < 2 || !overlay) &&
        (im.hidden || (im.src === images[view] && im.naturalWidth === width))), "registered underlay");
      for (const [i,letter] of [[2,"A"],[3,"H"]]) {
        const text = w("cap-" + i).textContent;
        assertW(text.includes(row[letter + "_dice"].toFixed(3)) &&
          text.includes(row[letter + "_matched"] + " matched") &&
          text.includes(row[letter + "_extra"] + " extra") &&
          text.includes(row[letter + "_missed"] + " missed"), "full crop scores");
      }
      ++recW.combinations;
    }
    recW.imagePlanes += Object.keys(images).length;
  }
  ++recW.fields;
}
changeW("view","dapi");
changeW("resolution","640");
changeW("ref","dapi");
changeW("field", firstW);
w("next").click();
assertW(w("field").value !== firstW, "next field");
w("prev").click();
assertW(w("field").value === firstW, "previous field");
const keyW = key => panesW[0].dispatchEvent(new KeyboardEvent("keydown",{key,bubbles:true}));
for (const z of [2,4]) {
  document.querySelector('#walls [data-z="' + z + '"]').click();
  const bounds = panesW[0].getBoundingClientRect();
  assertW(slidesW.every(s => Math.abs(s.getBoundingClientRect().width / bounds.width - z) < .01),
          "shared magnification");
  const before = slidesW[0].style.transform;
  keyW("ArrowRight");
  const moved = slidesW[0].style.transform;
  assertW(slidesW.every(s => s.style.transform === moved && moved !== before), "synchronized pan");
  for (const width of [320,160,80,640]) {
    changeW("resolution", String(width));
    await decodedW(mainImagesW);
    assertW(slidesW.every(s => s.style.transform === moved), "resolution preserves pan");
    checkScaleW(z);
  }
}
keyW("0");
checkScaleW(1);
keyW("+");
checkScaleW(2);
keyW("-");
checkScaleW(1);
const normalW = panesW[0].getBoundingClientRect().width;
w("expand").click();
assertW(panesW[0].getBoundingClientRect().width > normalW * 1.9, "larger panels");
checkScaleW(1);
w("expand").click();
checkScaleW(1);
const targetW = panesW[0].getBoundingClientRect();
panesW[0].dispatchEvent(new PointerEvent("pointermove", {
  clientX:targetW.x + targetW.width / 2, clientY:targetW.y + targetW.height / 2, bubbles:true
}));
assertW(panesW.every(p => !p.querySelector(".w-pointer").hidden), "linked pointer");
panesW[0].dispatchEvent(new PointerEvent("pointerleave"));
const jumpsW = [...document.querySelectorAll("a[data-field]")];
assertW(jumpsW.length === 9 && document.querySelectorAll(".w-locator").length === 6, "overview and tile links");
w("context-link").click();
assertW(w("whole").open, "whole sample opens from the viewer");
for (const link of jumpsW) {
  if (link.classList.contains("w-locator")) {
    const context = link.parentElement.getBoundingClientRect(), box = link.getBoundingClientRect();
    assertW(box.width > 5 && box.left >= context.left && box.right <= context.right &&
      box.top >= context.top && box.bottom <= context.bottom, "overview marker in bounds");
  }
  link.click();
  assertW(w("field").value === link.dataset.field && w("panes").dataset.field === link.dataset.field,
          "jump to " + link.dataset.field);
}
w("whole").open = false;
changeW("field", firstW);
for (const key of Object.keys(dataW.metrics)) {
  changeW("metric",key);
  const plot = w("plot"), metric = dataW.metrics[key];
  await untilW(() => plot.dataset.metric === key && plot.data?.length === 3, "plot " + key);
  assertW(plot.querySelectorAll(".scatterlayer .point").length === 18, "visible donor points");
  for (const [i,k] of [[1,"A"], [2,"H"]]) {
    const trace = plot.data[i];
    assertW(trace.x.length === 9 && trace.x.every((x,j) =>
      closeW(x, metric[k][j]) && trace.y[j] === dataW.donors[j]), "donor values for " + key);
    recW.plottedDonorScores += trace.x.length;
  }
  assertW(w("result").textContent.includes(metric.avgH.toFixed(3)), "summary for " + key);
}
changeW("metric","wall_dice");
await untilW(() => w("plot").dataset.metric === "wall_dice", "reset plot");
Plotly.Fx.hover(w("plot"), [{curveNumber:2,pointNumber:0}]);
await untilW(() => w("plot").querySelector(".hoverlayer .hovertext"), "Plotly hover");
Plotly.Fx.unhover(w("plot"));
for (const name of ["whole","score-table","folds","sources"]) {
  const detail = w(name), wasOpen = detail.open;
  detail.querySelector("summary").click();
  assertW(detail.open !== wasOpen, "details " + name);
  detail.querySelector("summary").click();
}
await decodedW([...document.querySelectorAll("#walls img, #methods img")]);
assertW(document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1, "page overflow");
return recW;
