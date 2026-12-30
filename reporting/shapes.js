(() => {
  "use strict";
  const el = id => document.getElementById("s-" + id);
  const data = JSON.parse(el("data").textContent);
  const select = attr => [...document.querySelectorAll("#shapes [data-" + attr + "]")];
  const press = (attr, value) => select(attr).forEach(button =>
    button.setAttribute("aria-pressed", String(button.dataset[attr] === String(value))));
  const records = Object.fromEntries(data.items.map(r => [r.name, r]));
  const colors = ["#dc5147", "#3eafd5"];
  const presets = {across:[0,0], oblique:[60,0], along:[90,0], graze:[90,80]};

  function cut() {
    const angle = Number(el("angle").value), percent = Number(el("offset").value);
    const theta = angle * Math.PI / 180, sin = Math.sin(theta), cos = Math.cos(theta), d = percent / 100;
    el("degrees").textContent = angle + "°";
    el("shift").textContent = percent + "%";
    el("angle").setAttribute("aria-valuetext", angle + " degrees");
    el("offset").setAttribute("aria-valuetext", percent + " percent of the radius");
    el("tube-caption").textContent = "Tube cut at " + angle + " degrees from transverse with offset " + percent + "%.";
    const choice = Object.keys(presets).find(k => presets[k][0] === angle && presets[k][1] === percent);
    press("cut", choice);
    // The 3D plane is (u sin θ, d + u cos θ, v). Project the same section shown at right
    // onto the tube with an orthographic view. The tube's projected axial half-length is 2.86.
    const q = .54, z = .5, y = Math.sqrt(1 - z*z);
    el("plane").setAttribute("transform",
      "matrix(" + [Math.sqrt(1-q*q)*sin + q*y*cos, z*cos, -q*z, y, q*y*d, z*d].join(" ") + ")");
    const nodes = [];
    for (const [i, radius] of [1, .64].entries()) {
      const tag = angle === 90 ? "rect" : "ellipse";
      if (angle === 90 && d >= radius) continue;
      const piece = document.createElementNS("http://www.w3.org/2000/svg", tag);
      const half = Math.sqrt(Math.max(0, radius*radius - d*d));
      const attrs = angle === 90 ? {x:-2.8, y:-half, width:5.6, height:2*half} :
        {cx:-d/cos, cy:0, rx:radius/cos, ry:radius};
      for (const [key, value] of Object.entries(attrs)) piece.setAttribute(key, value);
      piece.setAttribute("fill", colors[i]);
      nodes.push(piece);
    }
    el("slice").replaceChildren(...nodes);
    el("intersection").replaceChildren(...nodes.map(node => node.cloneNode(true)));
    const title = angle === 90 ? (d >= .64 ? "Wall alone" : "Two parallel walls") :
      (angle === 0 ? "Circular ring" : "Elliptical section");
    const text = angle === 90 ? (d >= .64 ? "The plane misses the lumen and runs through the wall." :
      "The blue lumen extends along the length of the cut.") :
      "The full outline is " + (1/cos).toFixed(2) + "× as long as it is wide." +
      ((1 + d) / cos > 2.8 ? " Part of it lies beyond this window." : "");
    const heading = document.createElement("strong");
    heading.textContent = title;
    el("outcome").replaceChildren(heading, document.createTextNode(text));
    el("slice-caption").textContent = title + ". " + text;
    const similar = choice && Object.keys(data.guide).find(k => data.guide[k].preset === choice);
    el("compare").dataset.match = similar || "";
    el("compare").textContent = similar ? "Inspect a similar skin profile ↑" : "Return to the skin examples ↑";
  }

  function preset(key) {
    [el("angle").value, el("offset").value] = presets[key];
    cut();
  }
  for (const b of select("cut")) b.addEventListener("click", () => preset(b.dataset.cut));
  for (const id of ["angle","offset"]) el(id).addEventListener("input", cut);
  cut();

  // Use the original WebPs. Crops are integer pixels on the 0.5 µm registered grid.
  const cache = new Map();
  function layer(record, key) {
    const id = record.name + key;
    if (!cache.has(id)) {
      // Draw on load. A separate decode() task can finish after the first offline screenshot.
      cache.set(id, new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error("Image unavailable for " + record.name + " " + key));
        image.src = record.images[key];
      }));
    }
    return cache.get(id);
  }
  function crop(canvas, image, span) {
    const size = 2*span, start = (data.width_px - size)/2;
    canvas.width = canvas.height = size;
    canvas.getContext("2d").drawImage(image, start, start, size, size, 0, 0, size, size);
  }
  // A one-pixel outer perimeter, including the spaces labeled as lumen within this instance.
  function outline(image, span) {
    const canvas = document.createElement("canvas");
    crop(canvas, image, span);
    const ctx = canvas.getContext("2d"), size = canvas.width;
    const {data:mask} = ctx.getImageData(0,0,size,size);
    const result = ctx.createImageData(size,size);
    for (let y = 1; y < size-1; y++) {
      for (let x = 1; x < size-1; x++) {
        const i = (y*size + x)*4;
        if (!mask[i] && (mask[i-4] || mask[i+4] || mask[i-4*size] || mask[i+4*size])) {
          result.data.set([255,231,84,255],i);
        }
      }
    }
    ctx.putImageData(result,0,0);
    return canvas;
  }
  const position = {shape:"round", example:0};
  let generation = 0;
  async function draw() {
    const token = ++generation;
    const {shape, example} = position;
    const guide = data.guide[shape];
    const r = records[shape + "-" + (example+1)];
    const span = el("width").value === "full" ? data.side_um : guide.span;
    const bar = span < 100 ? 10 : 25;
    const keys = [el("stain").value, "L", "A", "H", "target"];
    const images = await Promise.all(keys.map(k => layer(r,k)));
    if (token !== generation) return;
    const edge = el("outline").checked ? outline(images[4],span) : null;
    press("shape", shape);
    press("case", example);
    select("case").forEach((button, i) => {
      button.textContent = "Example " + (i+1) + " · " + records[shape + "-" + (i+1)].donor;
    });
    el("width").options[0].textContent = "Detail · " + guide.span + " µm";
    const titles = [keys[0] === "protein" ? "Protein stain" : "DAPI", "Protein mask", "Method A", "Method H"];
    titles.forEach((title, i) => {
      const canvas = el("pane-" + i);
      crop(canvas, images[i], span);
      if (edge) canvas.getContext("2d").drawImage(edge,0,0);
      canvas.setAttribute("aria-label", title + ", " + guide.title + ", " + r.physical_section +
        ", " + span + " micrometers across" + (edge ? ", yellow reference outline" : ""));
    });
    el("bar").dataset.fraction = bar/span;
    scaleBar();
    el("length").textContent = bar + " µm";
    el("location").textContent = r.physical_section + " · " + span + " µm across";
    el("caption").textContent = guide.title + ".";
    el("meaning").textContent = guide.text;
    el("cut").hidden = !guide.preset;
    el("cut").textContent = guide.preset ? "See this cut ↓" : "";
    el("note").textContent = guide.notes[example];
    el("metrics").textContent = r.section + " · " + r.physical_section + " · protein profile " + r.vessel +
      ". Total area " + r.area_um2 + " µm², enclosed area " + r.lumen_um2 + " µm², axis ratio " +
      r.axis_ratio.toFixed(2) + ". Held-out maps use a " + r.gap_um + " µm gap limit for A and a " +
      r.threshold + " threshold for H.";
    Object.assign(el("panes").dataset, {name:r.name, span, stain:keys[0], outline:!!edge});
  }
  function scaleBar() {
    el("bar").style.width = el("pane-0").getBoundingClientRect().width * el("bar").dataset.fraction + "px";
  }
  new ResizeObserver(scaleBar).observe(el("pane-0"));
  function display() {
    draw().catch(e => {
      el("note").textContent = "The profile could not be displayed. Open the complete HTML file in a browser.";
      console.error(e);
    });
  }
  for (const button of select("shape")) {
    const kind = button.dataset.shape;
    layer(records[kind + "-1"],"protein").then(image =>
      crop(button.querySelector("canvas"), image, data.guide[kind].span));
    button.addEventListener("click", () => {
      position.shape = kind;
      position.example = 0;
      display();
    });
  }
  for (const button of select("case")) {
    button.addEventListener("click", () => {
      position.example = Number(button.dataset.case);
      display();
    });
  }
  el("cut").addEventListener("click", () => preset(data.guide[position.shape].preset));
  el("compare").addEventListener("click", () => {
    const match = el("compare").dataset.match;
    if (match && position.shape !== match) {
      position.shape = match;
      position.example = 0;
      display();
    }
  });
  for (const key of ["stain","width","outline"]) el(key).addEventListener("change", display);
  display();
})();
