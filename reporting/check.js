(() => {
  const report = {errors:[], navigation:[], plots:{}, interactions:{}};
  const error = e => report.errors.push(String(e).slice(0,600));
  addEventListener('error',e=>error(e.message||e.target?.nodeName),true);
  addEventListener('securitypolicyviolation',e=>error('CSP '+e.violatedDirective+' '+e.blockedURI));
  addEventListener('unhandledrejection',e=>error(e.reason));
  console.error = (...args)=>error(args.join(' '));
  const require=(test,reason)=>{if(!test)throw Error(reason)};
  const paint=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
  const width=()=>{
    let d=document.documentElement;
    require(d.scrollWidth<=d.clientWidth+1,'Page overflow '+d.scrollWidth+'/'+d.clientWidth);
  };
  addEventListener('load',async()=>{
    try {
      const gallery = document.getElementById("s-panes");
      if (gallery) require(gallery.dataset.name === "round-1","Initial skin example did not load");
      await paint();
      report.viewport=[innerWidth,innerHeight];
      width();
      const pages = [...document.querySelectorAll(".nav-pages a")];
      report.pages = pages.map(a => a.getAttribute("href"));
      require(JSON.stringify(report.pages) === JSON.stringify(__PAGES__), "Page links");
      const current = pages.filter(a => a.getAttribute("aria-current") === "page");
      require(current.length === 1 && current[0].getAttribute("href") === __PAGE__, "Active report");
      for (let a of document.querySelectorAll('nav a[href^="#"]')) {
        const target=document.querySelector(a.hash);
        a.click(); await paint();
        require(location.hash===a.hash && target.getBoundingClientRect().top<innerHeight && target.getBoundingClientRect().bottom>0,'Navigation '+a.hash);
        report.navigation.push(a.hash);
      }
      let items=[...document.querySelectorAll('details')];
      require(items.length>0,'No technical sections');
      for (const d of items) {
        const original=d.open, s=d.querySelector('summary');
        s.click(); require(d.open!==original,'Details did not toggle');
        width(); s.click(); require(d.open===original,'Details did not reset');
      }
      report.details=items.length;
      for (const el of document.querySelectorAll('.js-plotly-plot')) {
        require(el._fullLayout && el.data?.length && el.querySelector('.main-svg'),'Plotly chart '+el.id);
        const point=el.querySelector('.scatterlayer .point,.scatterlayer .js-line,.barlayer .point path');
        require(!!point,'Missing Plotly marks '+el.id);
        report.plots[el.id]=el.data.length;
      }
      require(Object.keys(report.plots).length,'Missing charts');
      __STUDIES__
      await paint();
      width();
      const loaded=performance.getEntriesByType('resource').filter(e=>!e.name.startsWith('data:')&&!e.name.startsWith('blob:'));
      report.resourceRequests=loaded.length;
      require(!loaded.length,'Unexpected resources '+loaded.map(e=>e.name).join(','));
    } catch(e) {error(e+' '+e.stack)}
    window.dump('__MARKER__'+JSON.stringify(report)+'\n');
  });
})();
