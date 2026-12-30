// Follow the actual links from disk in both directions between each pair of reports.
(() => {
  const tour = __TOUR__;
  const send = result => window.dump("__MARKER__" + JSON.stringify(result) + "\n");
  addEventListener("load", async () => {
    try {
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const seen = window.name ? JSON.parse(window.name) : [];
      const section = location.pathname.split("/").pop() + location.hash;
      if (location.protocol !== "file:" || tour[seen.length] !== section) {
        throw Error("Expected " + tour[seen.length] + " and reached " + section);
      }
      if (location.hash) {
        const r = document.querySelector(location.hash)?.getBoundingClientRect();
        if (!r || r.top >= innerHeight || r.bottom <= 0) throw Error("Off screen " + section);
      }
      seen.push(section);
      if (seen.length === tour.length) {
        send({visited:seen});
        return;
      }
      const href = tour[seen.length];
      const link = [...document.links].find(a => a.getAttribute("href") === href);
      if (!link || !link.getClientRects().length) throw Error("No visible link to " + href);
      window.name = JSON.stringify(seen);
      link.click();
    } catch (e) {send({error:String(e)});}
  });
})();
