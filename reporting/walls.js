(() => {
  "use strict";
  const el = id => document.getElementById("w-" + id);
  const {fields, metrics, donors, sideUm, widths} = JSON.parse(el("data").textContent);
  const gallery = document.querySelector("#walls .w-panes");
  const panes = [...gallery.querySelectorAll(".w-window")];
  const buttons = [...document.querySelectorAll("#walls [data-z]")];
  const selector = el("field"), resolution = el("resolution");
  const explanations = {
    random: "Random vessel field",
    h_only: "Boxed profile matched by H and missed by A",
    a_only: "Boxed profile matched by A and missed by H",
    missed: "Boxed protein profile missed by both A and H",
    extra: "Boxed H profile without a matching protein label"
  };
  const clip = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  let zoom = 1, x = .5, y = .5, drag = null;
  function scale() {
    const bar = zoom === 1 ? 50 : zoom === 2 ? 25 : 10;
    const width = panes[0].getBoundingClientRect().width;
    gallery.classList.toggle("w-pixels", width * zoom >= 2 * Number(resolution.value));
    document.querySelector("#walls .w-scale i").style.width = (width * bar * zoom / sideUm) + "px";
    el("length").textContent = bar + " µm";
    const span = sideUm / zoom, pixels = Number(resolution.value) / zoom;
    el("span").textContent = span + " µm across · " + pixels + " × " + pixels + " px in view";
  }
  function transform() {
    const half = .5 / zoom;
    x = clip(x, half, 1 - half);
    y = clip(y, half, 1 - half);
    for (const pane of panes) {
      pane.querySelector(".w-slide").style.transform =
        "translate(" + ((.5 - x * zoom) * 100) + "%," + ((.5 - y * zoom) * 100) + "%) scale(" + zoom + ")";
    }
    buttons.forEach(b => b.setAttribute("aria-pressed", String(Number(b.dataset.z) === zoom)));
    gallery.dataset.magnified = String(zoom > 1);
    scale();
  }
  const hidePointer = () => panes.forEach(p => { p.querySelector(".w-pointer").hidden = true; });
  function show() {
    const field = fields[selector.selectedIndex];
    const mode = el("view").value, ref = el("ref").value;
    const images = field.images[resolution.value];
    const diff = mode === "diff", background = mode === "dapi" || mode === "protein";
    const source = [ "protein", ref, "A", "H" ];
    for (const [i, p] of panes.entries()) {
      const code = source[i], map = i > 1, key = map && diff ? "d" + code : code;
      const img = p.querySelector(".w-image"), under = p.querySelector(".w-under");
      const box = p.querySelector(".w-box"), caption = el("cap-" + i);
      const name = map ? "Method " + code : i === 0 ? "Protein stain" : ref === "L" ? "Protein mask" : "DAPI";
      const title = name + ", Steele skin section " + field.physical_section +
        ", " + (sideUm / resolution.value) + " µm per pixel";
      p.setAttribute("aria-label", title);
      img.alt = title + (diff && map ? ", profile differences" : "");
      if (img.getAttribute("src") !== images[key]) img.src = images[key];
      under.hidden = !(background && map);
      // Give decorative images a valid local source even while hidden.
      const base = images[background && map ? mode : "dapi"];
      if (under.getAttribute("src") !== base) under.src = base;
      box.hidden = !field.box;
      if (field.box) {
        const [left, top, right, bottom] = field.box;
        const percent = px => (100 * px / widths[0]) + "%";
        Object.assign(box.style, {left:percent(left), top:percent(top), width:percent(right-left+1), height:percent(bottom-top+1)});
      }
      caption.replaceChildren();
      const lead = document.createElement("strong");
      if (map) {
        lead.textContent = "Wall Dice " + field[code + "_dice"].toFixed(3);
        caption.append(lead, field[code + "_matched"] + " matched · " + field[code + "_extra"] +
          " extra · " + field[code + "_missed"] + " missed");
      } else {
        lead.textContent = i === 0 ? "Akoya" : ref === "L" ? "Generated label" : "Xenium";
        caption.append(lead, i === 0 ? "CD31 · CD34 · COL4 · SMA" : ref === "L" ? "Gray is unresolved" : "Nuclear stain");
      }
    }
    el("mask-key").hidden = diff;
    el("diff-key").hidden = !diff;
    el("position").textContent = (selector.selectedIndex + 1) + " of " + fields.length;
    el("location").textContent = field.section + " · Section " + field.physical_section;
    el("inspect").textContent = explanations[field.kind];
    gallery.dataset.field = field.name;
    gallery.dataset.width = resolution.value;
    hidePointer();
    scale();
  }
  function newField() {
    x = y = .5;
    show();
    transform();
  }
  function step(by) {
    selector.selectedIndex = (selector.selectedIndex + by + fields.length) % fields.length;
    newField();
  }
  el("prev").onclick = () => step(-1);
  el("next").onclick = () => step(1);
  selector.onchange = newField;
  for (const id of ["view", "ref", "resolution"]) el(id).onchange = show;
  el("expand").onclick = () => {
    const large = gallery.classList.toggle("w-large");
    el("expand").setAttribute("aria-pressed", String(large));
    scale();
  };
  const openOverview = () => { el("whole").open = true; };
  el("context-link").onclick = openOverview;
  if (location.hash === "#w-whole") openOverview();
  window.addEventListener("hashchange", () => { if (location.hash === "#w-whole") openOverview(); });
  for (const link of document.querySelectorAll("a[data-field]")) {
    link.onclick = () => {
      selector.value = link.dataset.field;
      zoom = 1;
      newField();
      selector.focus({preventScroll:true});
    };
  }
  buttons.forEach(b => { b.onclick = () => { zoom = Number(b.dataset.z); transform(); }; });
  for (const pane of panes) {
    pane.onpointerdown = e => {
      if (zoom === 1 || e.button !== 0) return;
      const width = pane.getBoundingClientRect().width;
      drag = {id:e.pointerId, x:e.clientX, y:e.clientY, startX:x, startY:y, width};
      pane.setPointerCapture(e.pointerId);
    };
    pane.onpointermove = e => {
      const rect = pane.getBoundingClientRect();
      if (drag && drag.id === e.pointerId) {
        x = drag.startX - (e.clientX - drag.x) / (zoom * drag.width);
        y = drag.startY - (e.clientY - drag.y) / (zoom * drag.width);
        transform();
      }
      const left = 100 * (e.clientX - rect.left) / rect.width;
      const top = 100 * (e.clientY - rect.top) / rect.height;
      for (const p of panes) {
        const ring = p.querySelector(".w-pointer");
        ring.hidden = left < 0 || left > 100 || top < 0 || top > 100;
        ring.style.left = left + "%";
        ring.style.top = top + "%";
      }
    };
    pane.onpointerleave = hidePointer;
    pane.onpointerup = pane.onpointercancel = pane.onlostpointercapture = () => { drag = null; hidePointer(); };
    pane.onkeydown = e => {
      const delta = .15 / zoom;
      if (e.key === "Escape" || e.key === "0") zoom = 1;
      else if (e.key === "+" || e.key === "=") zoom = Math.min(zoom * 2, 4);
      else if (e.key === "-") zoom = Math.max(zoom / 2, 1);
      else if (zoom > 1 && e.key === "ArrowLeft") x -= delta;
      else if (zoom > 1 && e.key === "ArrowRight") x += delta;
      else if (zoom > 1 && e.key === "ArrowUp") y -= delta;
      else if (zoom > 1 && e.key === "ArrowDown") y += delta;
      else return;
      e.preventDefault();
      transform();
    };
  }
  newField();
  new ResizeObserver(scale).observe(panes[0]);

  function plot() {
    const plot = el("plot"), key = el("metric").value, m = metrics[key];
    const lower = key === "split_share" || key === "merged_share";
    const points = (k, symbol, color) => ({
      type:"scatter", mode:"markers", name:"Method " + k, y:donors, x:m[k],
      marker:{symbol, size:11, color, line:{width:1.5, color:"#ffffff"}},
      hovertemplate:"%{y} · " + k + "   %{x:.3f}<extra></extra>"
    });
    const links = {type:"scatter", mode:"lines", hoverinfo:"skip", line:{color:"#adc2c3", width:2},
      x:m.A.flatMap((a,i) => [a,m.H[i],null]), y:donors.flatMap(d => [d,d,null])};
    const bounds = [...m.A, ...m.H];
    const lo = Math.max(0, Math.floor((Math.min(...bounds) - .035) * 10) / 10);
    const hi = Math.min(1, Math.ceil((Math.max(...bounds) + .035) * 10) / 10);
    const signed = v => (v > 0 ? "+" : "") + v.toFixed(3).replace("-", "−");
    el("result").textContent = "Mean A " + m.avgA.toFixed(3) + "   ·   H " + m.avgH.toFixed(3) +
      "   ·   H − A " + signed(m.delta) + " (95% CI " + signed(m.low) + " to " + signed(m.high) +
      "). " + (lower ? "Lower" : "Higher") + " values indicate better agreement.";
    plot.setAttribute("aria-label", "Paired donor scores for " + m.label);
    Plotly.react(plot, [links, points("A","diamond","#b54527"), points("H","circle","#006e70")], {
      margin:{t:8,b:32,l:57,r:24}, paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"rgba(0,0,0,0)",
      font:{family:"system-ui, sans-serif", size:13, color:"#152e39"}, hovermode:"closest", showlegend:false,
      xaxis:{range:[lo, hi], tickformat:".2f", nticks:6, gridcolor:"#d6e0df", zeroline:false, fixedrange:true},
      yaxis:{type:"category", categoryorder:"array", categoryarray:donors, autorange:"reversed",
        gridcolor:"#e4e8e5", fixedrange:true, tickfont:{size:12}}
    }, {responsive:true, displayModeBar:false, scrollZoom:false}).then(() => { plot.dataset.metric = key; });
  }
  el("metric").onchange = plot;
  if (window.Plotly) plot();
  else window.addEventListener("load", plot, {once:true});
})();
