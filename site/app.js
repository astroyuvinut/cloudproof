(() => {
  const results = window.CLOUDPROOF_RESULTS;
  const EMPTY = "Not measured yet";
  const LEVELS = [0, 25, 50, 75, 100];
  const MODELS = [
    { key: "camera", name: "Camera only" },
    { key: "radar", name: "Radar only" },
    { key: "both", name: "Camera and radar" }
  ];
  const METHODS = [
    { key: "otsu", name: "Radar threshold (Otsu)" },
    { key: "mndwi", name: "Camera water index (MNDWI)" },
    ...MODELS
  ];
  const METHOD_COLUMNS = [
    { key: "clear", name: "Clear sky" },
    { key: "cloudy", name: "Full cloud" },
    { key: "boliviaClear", name: "Bolivia, clear" },
    { key: "boliviaCloudy", name: "Bolivia, full cloud" },
    { key: "indiaClear", name: "India, clear" },
    { key: "indiaCloudy", name: "India, full cloud" }
  ];

  const byId = (id) => document.getElementById(id);
  const el = (tag, attributes = {}, ...children) => {
    const node = document.createElement(tag);
    Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
    node.append(...children);
    return node;
  };
  const svg = (tag, attributes = {}, text) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
    if (text !== undefined) node.textContent = text;
    return node;
  };

  const nearestLevel = (cover) =>
    LEVELS.reduce((best, level) => (Math.abs(level - cover) < Math.abs(best - cover) ? level : best));
  const formatScore = (score) =>
    score.sd == null ? score.mean.toFixed(2) : `${score.mean.toFixed(2)} ± ${score.sd.toFixed(2)}`;
  const curvePoint = (key, level) => (results.curve[key] || []).find((point) => point.cloud === level);

  const slider = byId("cloud");
  const scenes = results.scenes;
  let scene = scenes[0] || null;

  const cameraCanvas = byId("camera");
  const heroClouds = byId("hero-clouds");
  const heroFront = byId("hero-front");
  heroClouds.width = heroFront.width = 1120;
  heroClouds.height = heroFront.height = 630;
  const cameraGround = document.createElement("canvas");
  const heroField = new CloudScene.Clouds(560, 315, 5, 3, 301, [128, 138, 142]);
  const cameraField = scene ? null : new CloudScene.Clouds(384, 384, 3, 3, 907, [226, 230, 231]);

  const drawHero = (cover) => {
    heroField.render(cover);
    [heroClouds, heroFront].forEach((canvas) => {
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, canvas.width, canvas.height);
      heroField.drawTo(context, cover * 0.12);
    });
  };

  const drawCamera = (cover) => {
    const context = cameraCanvas.getContext("2d");
    context.drawImage(cameraGround, 0, 0);
    cameraField.render(cover);
    cameraField.drawTo(context, cover * 0.12);
  };

  const showImage = (frame, source, alt) => {
    let image = frame.querySelector("img");
    if (!image) {
      image = el("img", { width: 512, height: 512 });
      frame.replaceChildren(image);
    }
    image.src = source;
    image.alt = alt;
  };

  const mapFrames = {};
  MODELS.forEach(({ key, name }) => {
    const frame = el("div", { class: "frame" });
    mapFrames[key] = frame;
    byId("maps").append(el("figure", {}, frame, el("figcaption", {}, el("strong", {}, name))));
  });

  const drawMaps = (level) => {
    MODELS.forEach(({ key, name }) => {
      const source = scene && scene.maps && scene.maps[key] && scene.maps[key][level];
      if (source) showImage(mapFrames[key], source, `${name}: water found at ${level}% cloud`);
      else mapFrames[key].replaceChildren(el("p", { class: "empty" }, EMPTY));
    });
  };

  const drawEvidence = (level) => {
    showImage(byId("label-frame"), scene.label, `Hand-made water label for ${scene.name}`);
    const trust = scene.trust && scene.trust[level];
    byId("trust-figure").hidden = byId("trust-text").hidden = !trust;
    if (trust) showImage(byId("trust-frame"), trust, `Where the model relies on radar at ${level}% cloud`);
  };

  const readouts = {};
  MODELS.forEach(({ key, name }) => {
    const value = el("span", { class: "legend-value" });
    readouts[key] = value;
    byId("legend").append(
      el("li", {}, el("span", { class: `swatch series-${key}`, "aria-hidden": "true" }), el("span", {}, name), value)
    );
  });

  const plot = byId("plot");
  let guide = null;
  let plotScale = null;

  const drawPlot = () => {
    const width = plot.clientWidth;
    const height = Math.max(280, Math.min(460, width * 0.46));
    const pad = { left: 44, right: 16, top: 12, bottom: 52 };
    const x = (cloud) => pad.left + (cloud / 100) * (width - pad.left - pad.right);
    const y = (score) => height - pad.bottom - score * (height - pad.top - pad.bottom);
    const measured = MODELS.filter(({ key }) => results.curve[key]);
    const root = svg("svg", {
      width,
      height,
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": measured.length
        ? "Line chart of water IoU against cloud cover. The table below lists the values."
        : "Empty chart of water IoU against cloud cover. Not measured yet."
    });
    [0, 0.25, 0.5, 0.75, 1].forEach((score) => {
      root.append(svg("line", { class: "grid", x1: x(0), x2: x(100), y1: y(score), y2: y(score) }));
      root.append(svg("text", { class: "tick", x: pad.left - 10, y: y(score) + 4, "text-anchor": "end" }, String(score)));
    });
    LEVELS.forEach((level) => {
      const anchor = level === 100 ? "end" : "middle";
      root.append(svg("text", { class: "tick", x: x(level), y: height - pad.bottom + 22, "text-anchor": anchor }, `${level}%`));
    });
    root.append(svg("text", { class: "axis-name", x: x(50), y: height - 6, "text-anchor": "middle" }, "Cloud cover"));
    guide = svg("line", { class: "guide", y1: y(1), y2: y(0) });
    root.append(guide);

    measured.forEach(({ key }) => {
      const points = [...results.curve[key]].sort((a, b) => a.cloud - b.cloud);
      if (points.every((point) => point.sd != null)) {
        const upper = points.map((point) => `${x(point.cloud)},${y(Math.min(1, point.mean + point.sd))}`);
        const lower = points.map((point) => `${x(point.cloud)},${y(Math.max(0, point.mean - point.sd))}`).reverse();
        root.append(svg("polygon", { class: `band series-${key}`, points: [...upper, ...lower].join(" ") }));
      }
      root.append(svg("polyline", {
        class: `line series-${key}`,
        points: points.map((point) => `${x(point.cloud)},${y(point.mean)}`).join(" ")
      }));
      points.forEach((point) => {
        root.append(svg("circle", { class: `dot series-${key}`, cx: x(point.cloud), cy: y(point.mean), r: 4.5 }));
      });
    });

    plot.replaceChildren(root);
    if (!measured.length) plot.append(el("p", { class: "empty" }, EMPTY));
    plotScale = { x, left: pad.left, span: width - pad.left - pad.right };
  };

  const moveGuide = (cover) => {
    guide.setAttribute("x1", plotScale.x(cover));
    guide.setAttribute("x2", plotScale.x(cover));
  };

  const fillTable = (table, columns, rows) => {
    const head = el("tr", {}, el("th", { scope: "col" }, "Water IoU"));
    columns.forEach((name) => head.append(el("th", { scope: "col" }, name)));
    const body = el("tbody");
    rows.forEach(({ name, cells }) => {
      const row = el("tr", {}, el("th", { scope: "row" }, name));
      if (cells.some(Boolean)) {
        cells.forEach((score) => row.append(el("td", score ? {} : { class: "pending" }, score ? formatScore(score) : EMPTY)));
      } else {
        row.append(el("td", { class: "pending", colspan: columns.length }, EMPTY));
      }
      body.append(row);
    });
    table.replaceChildren(el("thead", {}, head), body);
  };

  const fillHeadline = () => {
    const slots = [
      { value: curvePoint("both", 100), format: formatScore, text: "Water IoU under full cloud, using camera and radar" },
      { value: curvePoint("camera", 100), format: formatScore, text: "Water IoU under full cloud, using the camera only" },
      { value: results.latencyMs, format: (ms) => `${ms} ms`, text: "Time to map one 512 x 512 image" }
    ];
    byId("headline").replaceChildren(
      ...slots.map(({ value, format, text }) =>
        el("div", {}, el("dt", {}, text), el("dd", value == null ? { class: "pending" } : {}, value == null ? EMPTY : format(value)))
      )
    );
  };

  const update = () => {
    const cover = Number(slider.value);
    const level = nearestLevel(cover);
    byId("cloud-value").textContent = `${cover}%`;
    slider.style.setProperty("--fill", `${cover}%`);
    slider.setAttribute("aria-valuetext", `${cover}% cloud cover`);
    byId("camera-note").textContent = cover === 100 ? "The ground is fully hidden." : `${100 - cover}% of the ground is visible.`;
    drawHero(cover / 100);
    if (scene) showImage(byId("camera-frame"), scene.camera[level], `Camera view of ${scene.name} at ${level}% cloud`);
    else drawCamera(cover / 100);
    drawMaps(level);
    if (scene) drawEvidence(level);
    moveGuide(cover);
    MODELS.forEach(({ key }) => {
      const point = curvePoint(key, level);
      readouts[key].textContent = point ? `${formatScore(point)} at ${level}% cloud` : EMPTY;
    });
  };

  let queued = false;
  const requestUpdate = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      update();
    });
  };

  const fitTitle = () => {
    const title = byId("title");
    title.style.fontSize = "100px";
    const available = title.clientWidth;
    const stacked = getComputedStyle(title).flexDirection === "column";
    const widths = [...title.children].map((part) => part.getBoundingClientRect().width);
    const natural = stacked ? Math.max(...widths) : widths.reduce((sum, width) => sum + width, 0);
    title.style.fontSize = `${(100 * available) / natural}px`;
  };

  const openScene = () => {
    showImage(byId("radar-frame"), scene.radar, `Radar view of ${scene.name}`);
    requestUpdate();
  };

  const rollIn = () => {
    const target = Number(slider.value);
    const startTime = performance.now();
    let cancelled = false;
    slider.addEventListener("input", () => { cancelled = true; }, { once: true });
    const step = (now) => {
      if (cancelled) return;
      const t = Math.min(1, Math.max(0, (now - startTime) / 1800));
      drawHero((target / 100) * (1 - (1 - t) ** 3));
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };

  CloudScene.paintHero(byId("hero-ground"));
  if (scene) {
    slider.step = 25;
    slider.value = 50;
    byId("illustration-note").textContent = "Sentinel-1 and Sentinel-2 images from Sen1Floods11. The added clouds are artificial.";
    byId("evidence").hidden = false;
    if (scenes.length > 1) {
      const select = byId("scene-select");
      scenes.forEach(({ name }, index) => select.append(el("option", { value: index }, name)));
      select.addEventListener("change", () => {
        scene = scenes[Number(select.value)];
        openScene();
      });
      byId("scene-picker").hidden = false;
    }
    openScene();
  } else {
    CloudScene.paintCamera(cameraGround);
    CloudScene.paintRadar(byId("radar"));
  }

  byId("status").hidden = MODELS.some(({ key }) => results.curve[key]);
  fillHeadline();
  fillTable(byId("curve-table"), LEVELS.map((level) => `${level}% cloud`),
    MODELS.map(({ key, name }) => ({ name, cells: LEVELS.map((level) => curvePoint(key, level)) })));
  fillTable(byId("methods-table"), METHOD_COLUMNS.map(({ name }) => name),
    METHODS.map(({ key, name }) => ({ name, cells: METHOD_COLUMNS.map((column) => (results.methods[key] || {})[column.key]) })));

  drawPlot();
  update();
  fitTitle();
  document.fonts.ready.then(fitTitle);
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) rollIn();

  slider.addEventListener("input", requestUpdate);
  plot.addEventListener("pointermove", (event) => {
    const position = event.clientX - plot.getBoundingClientRect().left - plotScale.left;
    const cover = Math.min(100, Math.max(0, (position / plotScale.span) * 100));
    slider.value = Math.round(cover);
    slider.dispatchEvent(new Event("input"));
  });
  let lastWidth = innerWidth;
  addEventListener("resize", () => {
    if (innerWidth === lastWidth) return;
    lastWidth = innerWidth;
    fitTitle();
    drawPlot();
    moveGuide(Number(slider.value));
  });
})();
