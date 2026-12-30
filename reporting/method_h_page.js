(() => {
  "use strict";
  const el = id => document.getElementById("mh-" + id);
  const data = JSON.parse(el("data").textContent);
  const nodes = [...document.querySelectorAll(".mh-node")];
  const skips = [...document.querySelectorAll(".mh-skip")];
  const shape = ([c, n]) => c + " × " + n + "²";
  const fmt = n => n.toLocaleString("en-US");
  let position = 0;

  function chooseStage(index) {
    position = (index + nodes.length) % nodes.length;
    const name = nodes[position].dataset.stage;
    const stage = data.stages[name];
    const partners = new Set();
    for (const link of skips) {
      const selected = [link.dataset.from, link.dataset.to].includes(name);
      link.classList.toggle("mh-on", selected);
      if (selected) partners.add(link.dataset.from === name ? link.dataset.to : link.dataset.from);
    }
    nodes.forEach((node, i) => {
      node.setAttribute("aria-pressed", String(i === position));
      node.classList.toggle("mh-linked", partners.has(node.dataset.stage));
    });
    el("stage").textContent = stage.title;
    el("explanation").textContent = stage.note;
    el("params").textContent = fmt(stage.params) + " parameters";
    el("shape").textContent = name === "input" ? "Six aligned inputs" : shape(stage.input) + " → " + shape(stage.output);
    el("units").textContent = stage.legend;
    const endpoints = el("range").querySelectorAll("span");
    endpoints.forEach((span, k) => span.textContent = stage.range[k].toFixed(2));
    el("map").alt = "BK30 · " + stage.title + " · " + stage.legend;
    el("map").src = "data:image/png;base64," + stage.png;
  }

  nodes.forEach((node, i) => {
    node.addEventListener("click", () => chooseStage(i));
    node.addEventListener("keydown", event => {
      const move = {ArrowRight:1, ArrowLeft:-1, ArrowDown:1, ArrowUp:-1}[event.key];
      if (move) {
        event.preventDefault();
        chooseStage(i + move);
        nodes[position].focus();
      }
    });
  });
  el("prev").addEventListener("click", () => chooseStage(position - 1));
  el("next").addEventListener("click", () => chooseStage(position + 1));
  chooseStage(nodes.findIndex(n => n.dataset.stage === "dec.1"));

  // Extract the exact 512-pixel panels of the archived display, without resizing the data.
  const channels = [...document.querySelectorAll(".mh-thumbs button")];
  let channel = 4;
  const masks = {};
  const preview = el("preview").getContext("2d", {willReadFrequently:true});
  function overlay() {
    const key = el("overlay").value;
    channels.forEach((button,i) => button.setAttribute("aria-pressed", String(i === channel)));
    const [name, caption] = data.channels[channel];
    el("under").textContent = name;
    el("definition").textContent = (channel + 1) + " · " + caption;
    el("wall").hidden = el("lumen").hidden = key === "none";
    el("ignore").hidden = key !== "L";
    el("preview").setAttribute("aria-label", name + " · " + el("overlay").selectedOptions[0].text);
    preview.drawImage(channels[channel].querySelector("canvas"), 0, 0);
    if (key === "none") return;
    const layer = masks[key];
    const tile = preview.getImageData(0, 0, 512, 512);
    for (let i = 0; i < layer.length; i += 4) {
      if (!layer[i] && !layer[i+1] && !layer[i+2]) continue;
      for (let j=0; j<3; j++) tile.data[i+j] = .8 * layer[i+j] + .2 * tile.data[i+j];
    }
    preview.putImageData(tile, 0, 0);
  }

  function inputs(imgs) {
    for (const key of ["H","L"]) {
      preview.drawImage(imgs[key], 0, 0);
      masks[key] = preview.getImageData(0, 0, 512, 512).data;
    }
    channels.forEach((button, i) => {
      const c = button.querySelector("canvas").getContext("2d");
      c.drawImage(imgs.sheet, (i%3)*520, Math.floor(i/3)*520, 512, 512, 0, 0, 512, 512);
      button.addEventListener("click", () => {channel = i; overlay();});
    });
    el("overlay").addEventListener("change", overlay);
    overlay();
  }
  // Paint in the final image load event so offline viewers can capture the first frame.
  el("preview")._ready = new Promise((resolve,reject) => {
    const imgs = {};
    let remaining = Object.keys(data.images).length;
    for (const [key,url] of Object.entries(data.images)) {
      const img = imgs[key] = new Image();
      img.onerror = () => reject(new Error("Could not load " + key));
      img.onload = () => {
        if (--remaining) return;
        try { inputs(imgs); resolve(); }
        catch (error) { reject(error); }
      };
      img.src = url;
    }
  });

  function foldChart() {
    const f = data.folds[el("fold").selectedIndex], metric = el("metric").value;
    const label = el("metric").selectedOptions[0].text;
    const lines = f.histories.map((fit, i) => ({
      type:"scatter", mode:"lines+markers", name:"Seed " + fit.seed,
      x:fit.step, y:fit[metric],
      line:{color:["#006e70","#b54527","#514999"][i],width:2.2,dash:["solid","dot","dash"][i]},
      marker:{
        symbol:fit.step.map((_, j) => j === fit.best ? "diamond" : "circle"),
        size:fit.step.map((_, j) => j === fit.best ? 11 : 5),
        line:{color:"#fff",width:.6}
      },
      hovertemplate:label + " %{y:.4f}<br>Step %{x:,}<extra>Seed " + fit.seed + "</extra>"
    }));
    const vals = data.folds.flatMap(r => r.histories.flatMap(fit => fit[metric]));
    const lo = Math.min(...vals), hi = Math.max(...vals), pad = .09 * (hi-lo);
    const xmax = Math.max(...lines.flatMap(t => t.x));
    const box = el("curves");
    const axis = {fixedrange:true,zeroline:false,gridcolor:"#d7e2e1"};
    box._drawn = Plotly.react(box, lines, {
      margin:{t:12,b:54,r:22,l:51}, height:315, hovermode:"closest", dragmode:false,
      font:{family:"system-ui, sans-serif", color:"#152e39",size:12},
      plot_bgcolor:"rgba(0,0,0,0)", paper_bgcolor:"rgba(0,0,0,0)",
      xaxis:{...axis,title:{text:"Optimization step",font:{size:13}},range:[0,xmax*1.045],nticks:5},
      yaxis:{...axis,range:[Math.max(0,lo-pad),hi+pad],tickformat:".2f",nticks:6},
      legend:{orientation:"h",y:1.05,x:0,itemclick:false,itemdoubleclick:false,font:{size:11}}
    }, {responsive:true,displayModeBar:false,scrollZoom:false});
    box.setAttribute("aria-label", label + " for validation donor " + f.validation + ". " +
      f.histories.map(fit => "Seed " + fit.seed + " at step " + fit.step[fit.best] +
        " reached " + fit[metric][fit.best].toFixed(4)).join(". "));
    const steps = f.histories.map(fit => fmt(fit.step[fit.best])).join(" · ");
    const info = [
      ["Training · " + f.train.length + " donors", f.train.join(", ") + ". " +
        f.trainingSections + " sections with " + fmt(f.trainingCells) + " cell records."],
      ["Validation · " + f.validation, f.name + " · cutoff " + f.threshold.toFixed(1) +
        ". Selected steps for seeds 11, 22 and 33 were " + steps + "."],
      ["Test · " + f.donor, "Wall Dice " + f.testDice.toFixed(3) + " across " +
        f.sections + (f.sections === 1 ? " section." : " sections.")]
    ];
    el("split").replaceChildren(...info.map(([title,body]) => {
      const p = document.createElement("p"), b = document.createElement("b");
      b.textContent = title;
      p.append(b,body);
      return p;
    }));
  }
  el("fold").addEventListener("change", foldChart);
  el("metric").addEventListener("change", foldChart);
  foldChart();
})();
