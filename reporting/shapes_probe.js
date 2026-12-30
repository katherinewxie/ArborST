// Compare each visible canvas with an independent crop of the source plane in the offline file.
const sp = key => document.getElementById("s-" + key);
const infoS = JSON.parse(sp("data").textContent);
const keysS = Object.keys(infoS.guide);
const logS = {profiles:0, views:0, images:0, masks:0, cuts:0};
const checkS = (v, msg) => { if (!v) throw new Error("Section shapes " + msg); };
const changeS = (key, value, type="change") => {
  sp(key).value = value;
  sp(key).dispatchEvent(new Event(type,{bubbles:true}));
};
const buttonS = (name, value) => document.querySelector('#shapes [data-' + name + '="' + value + '"]');
const readyS = async (r, span, stain, outlined) => {
  for (let i=0; i<250; ++i) {
    const state = sp("panes").dataset;
    if (state.name === r && Number(state.span) === span && state.stain === stain &&
        state.outline === String(outlined)) return;
    await new Promise(resolve => setTimeout(resolve,20));
  }
  throw new Error("Profile failed to render " + r);
};
const geometryS = (r, span) => {
  const rect = sp("pane-0").getBoundingClientRect();
  checkS(rect.width > 100 && Math.abs(rect.height-rect.width)<1, "square images");
  checkS(sp("location").textContent.includes(r.physical_section) &&
         sp("metrics").textContent.includes(r.axis_ratio.toFixed(2)), "source profile");
  const bar = sp("bar").getBoundingClientRect().width * span / rect.width;
  checkS(Math.abs(bar - parseFloat(sp("length").textContent)) < .05, "physical scale");
  checkS(document.documentElement.scrollWidth <= document.documentElement.clientWidth+1, "overflow");
};
const canvasS = document.createElement("canvas");
canvasS.width = canvasS.height = infoS.width_px;
const ctxS = canvasS.getContext("2d", {willReadFrequently:true});
checkS(keysS.join() === "round,oval,long,ribbon,arc,fork" && infoS.items.length === 12, "coverage");
checkS(sp("panes").dataset.name === "round-1", "initial profile");
for (const c of document.querySelectorAll("#s-gallery canvas, #s-panes canvas")) {
  const pixels = c.getContext("2d").getImageData(0,0,c.width,c.height).data;
  checkS(pixels.some((v,i) => i%4 !== 3 && v > 128), "empty first frame");
}
for (const kind of keysS) {
  const g = infoS.guide[kind], btn = buttonS("shape", kind);
  btn.click();
  for (let n=0; n<2; n++) {
    const r = infoS.items.find(x => x.name === kind+"-"+(n+1));
    if (n) buttonS("case", n).click();
    await readyS(r.name, g.span, "protein", false);
    checkS(btn.getAttribute("aria-pressed") === "true" && buttonS("case",n).getAttribute("aria-pressed") === "true" &&
        sp("note").textContent === g.notes[n] && sp("cut").hidden === !g.preset, "selection");
    checkS(btn.querySelector("canvas").width === g.span * 2, "thumbnail");
    const images = {};
    for (const [key,source] of Object.entries(r.images)) {
      const image = new Image();
      image.src = source;
      await image.decode();
      checkS(image.naturalWidth === 384 && image.naturalHeight === 384, "image dimensions");
      images[key] = image;
      logS.images++;
    }
    for (const [mode, span] of [["detail",g.span],["full",infoS.side_um]]) {
      changeS("width", mode);
      for (const stain of ["protein","dapi"]) {
        changeS("stain", stain);
        await readyS(r.name, span, stain, false);
        geometryS(r,span);
        const dim = 2*span, start = (infoS.width_px-dim)/2;
        [stain,"L","A","H"].forEach((key,i) => {
          const c = sp("pane-"+i);
          checkS(c.width === dim && c.height === dim, "resolution");
          ctxS.drawImage(images[key],0,0);
          const expected = ctxS.getImageData(start,start,dim,dim).data;
          const observed = c.getContext("2d").getImageData(0,0,dim,dim).data;
          checkS(expected.every((v,i) => observed[i] === v), r.name + " " + key + " registration");
        });
        logS.views++;
      }
    }
    sp("outline").click();
    await readyS(r.name,infoS.side_um,"dapi",true);
    for (let j=0;j<4;j++) {
      const pixels = sp("pane-"+j).getContext("2d").getImageData(0,0,384,384).data;
      let yellow = 0;
      for (let i=0;i<pixels.length;i+=4) {
        if (pixels[i] === 255 && pixels[i+1] === 231 && pixels[i+2] === 84) yellow++;
      }
      checkS(yellow > 80,"reference outline");
      logS.masks++;
    }
    sp("outline").click();
    changeS("stain","protein");
    changeS("width","detail");
    await readyS(r.name,g.span,"protein",false);
    logS.profiles++;
  }
  if (g.preset) {
    sp("cut").click();
    checkS(location.hash === "#cut-plane" && buttonS("cut",g.preset).getAttribute("aria-pressed") === "true",
      "linked cut " + kind);
  }
}
// Validate center, radii and limiting parallel-plane case, including cuts on both sides of the lumen boundary.
for (const [theta,d] of [[0,0],[60,0],[80,.35],[89,.95],[90,0],[90,.60],[90,.65],[90,.8],[90,.95]]) {
  changeS("angle",theta,"input");
  changeS("offset",Math.round(d*100),"input");
  const parts = [...sp("slice").children];
  checkS(sp("degrees").textContent === theta+"°" && parts.length === (theta === 90 && d >= .64 ? 1 : 2),
         "plane " + theta);
  checkS(sp("slice").innerHTML === sp("intersection").innerHTML, "3D and section agree");
  parts.forEach((node,i) => {
    const r = i ? .64 : 1;
    const num = key => Number(node.getAttribute(key));
    const close = (a,b) => Math.abs(a-b) < 1e-6;
    if (theta === 90) {
      checkS(node.localName === "rect" && close(num("height"),2*Math.sqrt(r*r-d*d)), "parallel width");
    } else {
      const c = Math.cos(theta*Math.PI/180);
      checkS(node.localName === "ellipse" && close(num("cx"),-d/c) && close(num("rx"),r/c) &&
             close(num("ry"),r), "oblique ellipse");
    }
  });
  logS.cuts++;
}
for (const preset of ["across","along","graze","oblique"]) {
  const btn = buttonS("cut",preset);
  btn.click();
  checkS(btn.getAttribute("aria-pressed") === "true",preset);
  sp("compare").click();
  const kind = keysS.find(k => infoS.guide[k].preset === preset);
  await readyS(kind+"-1",infoS.guide[kind].span,"protein",false);
  checkS(location.hash === "#shapes","link from diagram");
}
// The projection is affine in offset. Check all angle settings at both ends of the offset range.
logS.projections = 0;
const planeS = sp("plane"), svgS = planeS.ownerSVGElement;
for (const shift of [0,95]) {
  changeS("offset",shift,"input");
  for (let theta=0;theta<=90;theta++) {
    changeS("angle",theta,"input");
    const matrix = svgS.getScreenCTM().inverse().multiply(planeS.getScreenCTM());
    for (const u of [-2.8,2.8]) for (const v of [-1.5,1.5]) {
      const p = new DOMPoint(u,v).matrixTransform(matrix);
      checkS(p.x>0 && p.x<380 && p.y>0 && p.y<250,"plane clipped at " + theta + " / " + shift);
    }
    logS.projections++;
  }
}
buttonS("cut","oblique").click();
buttonS("shape","round").click();
await readyS("round-1",64,"protein",false);
return logS;
