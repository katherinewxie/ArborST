(() => {
  "use strict";
  const at = key => document.getElementById("ma-" + key);
  const {scenes, metrics} = JSON.parse(at("data").textContent);
  const limits = [...document.querySelectorAll("#geometry [data-gap]")];
  const widths = [...document.querySelectorAll("#tissue [data-width]")];
  const channels = ["protein", "dapi", "A", "L"];
  const explanation = {
    BK27_d1: "At 2 µm there are three separate profiles. At 4 µm only cells 1 and 2 join. At 8 µm all three bridges pass, leaving a candidate lumen. The cells stay fixed through all three settings.",
    BK27_2: "These two cells can join even though a different cell’s nucleus partly overlaps the strip. The amount of overlap matters. A nucleus near the path does not automatically veto it.",
    BK22_1: "At 8 µm, the direct route between cells 1 and 4 fails. The longer link between 1 and 3 meets less nuclear material. Together with the existing cell contacts, it connects the group.",
    BK21_1: "Cells 2 and 4 lie side by side. A rejects a direct bridge across their long axes at 4 and 8 µm. Nearby cell contacts still make a single profile. Orange pixels here come from local closing.",
    BK51_d1: "This gap falls within the 8 µm limit, but the combined cost of distance, orientation and obstruction is too high. Local closing still fills a small notch between the touching cells."
  };
  let name = at("case").value, gap = 8, span = 80;
  const segment = ends => "M" + ends[0].join(",") + "L" + ends[1].join(",");
  const path = (cls, d) => '<path class="' + cls + '" d="' + d + '"/>';
  const count = (n, singular, plural=singular+"s") => n + " " + (n === 1 ? singular : plural);
  function proposal(e, selected, size) {
    const blocked = !["accepted", "distance"].includes(e.code);
    const d = segment(e.ends);
    let marks = selected ? path("ma-chord", segment(e.centers)) : "";
    if (e.code !== "distance") marks += path(blocked ? "ma-strip ma-reject" : "ma-strip", d);
    marks += path(e.code === "distance" ? "ma-track ma-too-far" : "ma-track", d);
    if (blocked) {
      const x = (e.ends[0][0] + e.ends[1][0]) / 2;
      const y = (e.ends[0][1] + e.ends[1][1]) / 2;
      const r = size * .021;
      marks += path("ma-cross", "M" + (x-r) + "," + (y-r) + "l" + 2*r + "," + 2*r +
                    "M" + (x+r) + "," + (y-r) + "l" + (-2*r) + "," + 2*r);
    }
    return '<g data-decision="' + e.code + '" class="' + (selected ? "ma-selected" : "ma-unselected") +
      '">' + marks + "</g>";
  }
  function describe(e) {
    const title = "Cells " + e.pair + " · " + e.gap.toFixed(2) + " µm · ";
    const bound = "the " + gap + " µm limit";
    const occupancy = (e.blocked * 100).toFixed(1) + "%";
    if (e.code === "distance") {
      return [title + "Outside the search", "The shortest gap exceeds " + bound + ". A stops before testing obstruction and orientation."];
    }
    if (e.code === "nuclear_obstruction") {
      return [title + "Blocked by a nucleus", "Other nuclei cover " + occupancy + " of the proposed strip, above the 55% cutoff."];
    }
    if (e.code === "parallel_vessel_bridge") {
      return [title + "Sideways link rejected", "Both elongated cells point across the pale line joining their centers. The side-by-side rule prevents a shortcut between them."];
    }
    const cost = e.cost.toFixed(3);
    if (e.code === "cost_exceeded") {
      return [title + "Cost too high", "The gap fits within " + bound + " and obstruction is " + occupancy +
        ". Adding distance, orientation and obstruction gives a cost of " + cost + ", above 1.25."];
    }
    return [title + "Bridge accepted", "The gap fits within " + bound + ". Nuclear obstruction is " +
      occupancy + " and the combined cost is " + cost + ", below 1.25."];
  }
  function renderGeometry() {
    const s = scenes[name], r = s.states[gap], selected = at("pair").selectedIndex;
    const viewBox = "-0.5 -0.5 " + s.width + " " + s.height;
    const ruler = path("ma-ruler", "M" + (.065*s.width) + "," + (.91*s.height) + "h5");
    const marks = r.edges.map((e, i) => proposal(e, i === selected, s.width)).join("");
    const layers = {
      cells:s.layers.background + s.layers.badges,
      tests:s.layers.background + marks + s.layers.axes,
      map:path("ma-sampled", r.paths.cell_evidence) + path("ma-added", r.paths.inferred) + path("ma-space", r.paths.lumen)
    };
    for (const [k, layer] of Object.entries(layers)) {
      at(k).setAttribute("viewBox", viewBox);
      at(k).innerHTML = layer + ruler;
    }
    const accepted = r.edges.filter(e => e.code === "accepted").length;
    at("cells-cap").textContent = "Numbered cell polygons support " + r.areas.cell_evidence +
      " µm² of wall. Purple shapes are potential nuclear obstacles.";
    at("tests-cap").textContent = count(accepted, "bridge") + " and " + count(r.contacts, "direct contact") +
      ". Dark dashes show cell axes. White joins the selected centers.";
    at("map-cap").textContent = count(r.profiles, "profile") + " · " + r.areas.inferred +
      " µm² of inferred wall · " + r.areas.lumen + " µm² of candidate lumen.";
    for (const k of Object.keys(layers)) at(k).setAttribute("aria-label", at(k+"-cap").textContent);
    at("origin").textContent = "Steele skin · " + name + " · " + s.width + " × " + s.height +
      " µm. The black bars span 5 µm. Each view uses the same coordinates. A draws the final map on a 1 µm grid.";
    const [status, reason] = describe(r.edges[selected]);
    at("outcome").textContent = status;
    at("reason").textContent = reason;
    at("reading").textContent = explanation[name];
    limits.forEach(b => b.setAttribute("aria-pressed", String(Number(b.dataset.gap) === gap)));
  }
  function renderTissue() {
    const s = scenes[name];
    const clamp = x => Math.max(0, Math.min(320 - span, x));
    const u = clamp(s.x + (s.width - span)/2), v = clamp(s.y + (s.height - span)/2);
    const percent = value => (value * 100 / span) + "%";
    const bar = span === 80 ? 10 : 50;
    for (const key of channels) {
      const image = at("img-"+key);
      if (image.dataset.field !== name) {
        image.src = s.images[key];
        image.dataset.field = name;
      }
      image.style.transform = "translate(" + percent(-u) + "," + percent(-v) + ") scale(" + 320/span + ")";
      const frame = image.parentElement;
      Object.assign(frame.querySelector(".ma-box").style, {
        left:percent(s.x-u), top:percent(s.y-v), width:percent(s.width), height:percent(s.height)
      });
      frame.querySelector(".ma-bar").style.width = percent(bar);
    }
    at("trace").setAttribute("viewBox", "-0.5 -0.5 " + s.width + " " + s.height);
    at("trace").innerHTML = at("outline").checked ? s.layers.cells : "";
    at("span").textContent = span + " µm across · " + bar + " µm bars";
    at("box-reading").textContent = s.observation;
    at("field").textContent = name + " · " + s.section + ". The full 320 µm field has wall Dice " +
      s.dice.toFixed(3) + " with " + s.matched + " matched, " + s.extra + " extra and " + s.missed +
      " missed profiles. The grid spacing is 0.5 µm.";
    widths.forEach(b => b.setAttribute("aria-pressed", String(Number(b.dataset.width) === span)));
  }
  function select(nameIn) {
    name = nameIn;
    at("case").value = at("region").value = name;
    const pairs = scenes[name].states[8].edges;
    at("pair").replaceChildren(...pairs.map(e => new Option("Cells " + e.pair, e.pair)));
    at("pair").selectedIndex = 0;
    at("pair").disabled = pairs.length === 1;
    renderGeometry();
    renderTissue();
  }
  at("case").onchange = e => select(e.target.value);
  at("region").onchange = e => select(e.target.value);
  at("pair").onchange = renderGeometry;
  at("outline").onchange = renderTissue;
  limits.forEach(b => { b.onclick = () => { gap = Number(b.dataset.gap); renderGeometry(); }; });
  widths.forEach(b => { b.onclick = () => { span = Number(b.dataset.width); renderTissue(); }; });
  select(name);

  function plot() {
    const key = at("metric").value, m = metrics[key];
    const trace = (label, y, avg) => ({
      type:"scatter", mode:"lines+markers", name:label, x:[2,4,8], y,
      line:{color:avg?"#b54527":"#75969d",width:avg?3:1.4},
      marker:{size:avg?10:7, color:avg?"#b54527":"#507d82",symbol:avg?"diamond":"circle"},
      hovertemplate:label+" · %{x} µm · %{y:.4f}<extra></extra>"
    });
    const traces = Object.entries(m.values).map(([d,row]) => trace(d,row,false));
    traces.push(trace("Donor mean",m.means,true));
    const graph = at("plot");
    graph.setAttribute("aria-label", m.label + " by donor at gap limits of 2, 4 and 8 µm");
    at("summary").textContent = "Mean " + m.label.toLowerCase().replace("dice","Dice").replace("f1","F1") +
      " at 2, 4 and 8 µm was " + m.means[0].toFixed(3) + ", " + m.means[1].toFixed(3) + " and " +
      m.means[2].toFixed(3) + ". Hover over a point for its donor and value.";
    Plotly.react(graph, traces, {
      margin:{l:54,t:12,r:20,b:40}, showlegend:false, hovermode:"closest",
      font:{family:"system-ui,sans-serif",color:"#152e39",size:13},
      xaxis:{range:[1.6,8.4],tickvals:[2,4,8],ticktext:["2 µm","4 µm","8 µm"],
        fixedrange:true,gridcolor:"#dde6e5"},
      yaxis:{tickformat:".2f",nticks:6,fixedrange:true,gridcolor:"#e1e9e8"}
    },{responsive:true,displayModeBar:false,scrollZoom:false}).then(() => { graph.dataset.metric = key; });
  }
  at("metric").onchange = plot;
  if (window.Plotly) plot();
  else window.addEventListener("load", plot, {once:true});
})();
