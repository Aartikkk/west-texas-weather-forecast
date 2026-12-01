/* West Texas Weather Forecast: a "time machine" over every test-year forecast (2022 on).
   Three pages share one station and day (chosen in the bar at the top):
     Forecast  - map, the station's forecast vs what happened, and the Ask box (crop guides + Claude)
     Look back - timeline with Play, the chart around the day, all stations that day
     Accuracy  - model comparison and the daily miss calendar
   Data: /stations, /timeline, /notable, /test-forecasts, /guides, /ask (all from the same API). */
(function () {
  "use strict";

  var LUBBOCK = { lat: 33.5779, lon: -101.8552 };
  var MILE = 1609.344;
  var DEFAULT_STATION = "USW00023042";
  var WINDOW = 45;            // chart and calendar show this many days either side of the chosen day
  var PLAY_MS = 280;
  var DAY_MS = 86400000;
  var MIN_REPORTING = 20;     // "Latest" means the newest day most stations had reported

  var S = {
    stations: [], byId: {}, start: null, data: {},      // data[station][dayNumber] = [forecast, real]
    days: [], dayIndex: {}, heatLine: 93, heatDay: 95,  // days = /timeline rows (dates with data)
    di: 0, latest: 0, station: DEFAULT_STATION, mode: "real", sort: { key: "miles", dir: 1 }, playing: null,
    view: "forecast", guides: []
  };
  var VIEWS = { "/": "forecast", "/look-back": "lookback", "/accuracy": "accuracy" };
  var PATHS = { forecast: "/", lookback: "/look-back", accuracy: "/accuracy" };
  var map, markers = {}, labels = {}, chartHover = null;

  // ---------- helpers ----------
  function $(id) { return document.getElementById(id); }
  function el(tag, attrs, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function svgEl(tag, attrs) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    return e;
  }
  function day(isoStr) { return new Date(isoStr + "T00:00:00Z"); }
  function iso(d) { return d.toISOString().slice(0, 10); }
  function fmt(isoStr, o) { return day(isoStr).toLocaleDateString("en-US", Object.assign({ timeZone: "UTC" }, o)); }
  function fmtLong(s) { return fmt(s, { weekday: "short", month: "short", day: "numeric", year: "numeric" }); }
  function fmtFull(s) { return fmt(s, { weekday: "long", month: "long", day: "numeric", year: "numeric" }); }
  function fmtShort(s) { return fmt(s, { month: "short", day: "numeric" }); }
  function fmtMY(s) { return fmt(s, { month: "short", year: "numeric" }); }
  function getJSON(url) {
    return fetch(url).then(function (r) { if (!r.ok) throw new Error(url + " " + r.status); return r.json(); });
  }
  function signed(v) { return (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(1); }
  function dayNum(isoStr) { return Math.round((day(isoStr) - day(S.start)) / DAY_MS); }
  function isoFromNum(n) { return iso(new Date(day(S.start).getTime() + n * DAY_MS)); }
  function curDate() { return S.days[S.di].date; }
  function rowFor(sid, isoStr) {
    var r = S.data[sid] && S.data[sid][dayNum(isoStr)];
    return r ? { forecast: r[0], real: r[1], miss: Math.round((r[0] - r[1]) * 10) / 10 } : null;
  }
  function outcome(r) {
    var hot = r.real >= S.heatDay, flagged = r.forecast >= S.heatLine;
    return hot && flagged ? "caught" : hot ? "missed" : flagged ? "false_alarm" : "none";
  }

  // Real high -> colour step t0..t5 (same steps as the map key)
  var TEMP_STEPS = [50, 65, 80, 90, 100];
  var TEMP_LABELS = ["<50", "50–64", "65–79", "80–89", "90–99", "100+ °F"];
  function tempClass(v) { var i = 0; while (i < TEMP_STEPS.length && v >= TEMP_STEPS[i]) i++; return "t" + i; }
  // Forecast minus real -> m0 (too low) .. m3 (within 2 °F) .. m6 (too high)
  function missClass(d) {
    return d <= -9 ? "m0" : d <= -5 ? "m1" : d < -2 ? "m2" : d <= 2 ? "m3" : d < 5 ? "m4" : d < 9 ? "m5" : "m6";
  }
  function sunIcon(size, filled) {
    var s = svgEl("svg", { width: size, height: size, viewBox: "0 0 20 20", "aria-hidden": "true" });
    s.appendChild(svgEl("circle", { cx: 10, cy: 10, r: 4, fill: filled ? "currentColor" : "none", stroke: "currentColor", "stroke-width": 1.6 }));
    for (var i = 0; i < 8; i++) {
      var a = i * Math.PI / 4;
      s.appendChild(svgEl("line", { x1: 10 + Math.cos(a) * 6.5, y1: 10 + Math.sin(a) * 6.5, x2: 10 + Math.cos(a) * 9, y2: 10 + Math.sin(a) * 9,
        stroke: "currentColor", "stroke-width": 1.6, "stroke-linecap": "round" }));
    }
    return s;
  }
  function tipRows(tip, title, rows) {
    tip.innerHTML = "";
    tip.appendChild(el("b", null, title));
    rows.forEach(function (p) {
      var row = el("div", { class: "row" });
      row.appendChild(el("span", null, p[0]));
      row.appendChild(el("span", null, p[1]));
      tip.appendChild(row);
    });
  }
  function placeTip(tip, box, x, y) {
    tip.style.display = "block";
    var left = x + 14;
    if (left + tip.offsetWidth > box.clientWidth) left = x - 14 - tip.offsetWidth;
    tip.style.left = Math.max(0, left) + "px";
    tip.style.top = y + "px";
  }

  // ---------- theme ----------
  function setupTheme() {
    var btn = $("theme-toggle");
    function label() { btn.textContent = document.documentElement.dataset.theme === "dark" ? "Light mode" : "Dark mode"; }
    label();
    btn.addEventListener("click", function () {
      var next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("theme", next); } catch (e) {}
      label();
      if (S.days.length) render();
    });
  }

  // ---------- map ----------
  function setupMap(counties) {
    map = L.map("map", { zoomSnap: 0.25, scrollWheelZoom: false }).setView([LUBBOCK.lat, LUBBOCK.lon], 7);
    fitRing();
    map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
    map.attributionControl.addAttribution("Counties: US Census Bureau");
    L.geoJSON(counties, { style: function () { return { className: "county" }; }, interactive: false }).addTo(map);
    [50, 100].forEach(function (mi) {
      L.circle([LUBBOCK.lat, LUBBOCK.lon], { radius: mi * MILE, className: "ring", interactive: false }).addTo(map);
      L.marker([LUBBOCK.lat - (mi * MILE) / 111320, LUBBOCK.lon], { interactive: false, keyboard: false,
        icon: L.divIcon({ className: "ring-label", html: "<span>" + mi + " mi</span>", iconSize: null, iconAnchor: [0, 20] }) }).addTo(map);
    });
    window.addEventListener("resize", function () { map.invalidateSize(); fitRing(); });
  }
  function fitRing() {
    var dLat = 100 / 69, dLon = 100 / (69 * Math.cos(LUBBOCK.lat * Math.PI / 180));
    map.fitBounds([[LUBBOCK.lat - dLat, LUBBOCK.lon - dLon], [LUBBOCK.lat + dLat, LUBBOCK.lon + dLon]], { padding: [14, 14] });
  }

  function markerIcon(sid) {
    var r = rowFor(sid, curDate()), sel = sid === S.station, size = 28, c = 14;
    var cls = r ? (S.mode === "real" ? tempClass(r.real) : missClass(r.miss)) : "";
    var s = svgEl("svg", { width: size, height: size, viewBox: "0 0 28 28", class: cls });
    if (sel) s.appendChild(svgEl("circle", { cx: c, cy: c, r: 11.5, class: "m-sel" }));
    if (r && S.mode === "real" && r.real >= S.heatDay) {
      for (var i = 0; i < 8; i++) {
        var a = i * Math.PI / 4;
        s.appendChild(svgEl("line", { x1: c + Math.cos(a) * 7.5, y1: c + Math.sin(a) * 7.5, x2: c + Math.cos(a) * 9.8, y2: c + Math.sin(a) * 9.8, class: "m-ray" }));
      }
    }
    s.appendChild(svgEl("circle", { cx: c, cy: c, r: sel ? 7 : 5.5, class: r ? "m-dot" : "m-none" }));
    return L.divIcon({ className: "stn", html: s.outerHTML, iconSize: [size, size], iconAnchor: [c, c] });
  }
  function tipText(s) {
    var r = rowFor(s.station_id, curDate());
    if (!r) return s.station_name + " · no forecast this day";
    return s.station_name + " · forecast " + Math.round(r.forecast) + " °F · real " + Math.round(r.real) + " °F";
  }
  function addMarkers() {
    S.stations.forEach(function (s) {
      markers[s.station_id] = L.marker([s.lat, s.lon], { icon: markerIcon(s.station_id), keyboard: false })
        .bindTooltip(function () { return tipText(s); }, { className: "tip", direction: "top", offset: [0, -10] })
        .on("click", function () { selectStation(s.station_id); })
        .addTo(map);
    });
  }
  function refreshMarkers() {
    S.stations.forEach(function (s) {
      var m = markers[s.station_id];
      m.setIcon(markerIcon(s.station_id));
      m.setZIndexOffset(s.station_id === S.station ? 1000 : 0);
    });
    var want = {}; want[DEFAULT_STATION] = 1; want[S.station] = 1;
    Object.keys(labels).forEach(function (id) { if (!want[id]) { map.removeLayer(labels[id]); delete labels[id]; } });
    Object.keys(want).forEach(function (id) {
      var s = S.byId[id];
      if (!s || labels[id]) return;
      labels[id] = L.marker([s.lat, s.lon], { interactive: false, keyboard: false,
        icon: L.divIcon({ className: "place-label", html: "<span>" + s.station_name + "</span>", iconSize: null, iconAnchor: [-11, 9] }) }).addTo(map);
    });
  }
  function drawMapKey() {
    var key = $("map-key");
    key.innerHTML = "";
    var real = S.mode === "real";
    key.appendChild(el("p", { class: "key-title" }, real ? "Real high that day" : "Forecast minus real high"));
    var scale = el("div", { class: "scale" });
    (real ? TEMP_LABELS : ["−9", "−5", "−2", "±2", "+2", "+5", "+9 °F"]).forEach(function (t, i) {
      var sp = el("span", { class: real ? "t" + i : "m" + i });
      sp.appendChild(el("i"));
      sp.appendChild(document.createTextNode(t));
      scale.appendChild(sp);
    });
    key.appendChild(scale);
    var more = el("div", { class: "key-more" });
    if (real) {
      var h = el("span"); var ic = sunIcon(14, true); ic.setAttribute("class", "heat-ic"); h.appendChild(ic);
      h.appendChild(document.createTextNode("Heat day (95 °F+)")); more.appendChild(h);
    } else {
      more.appendChild(el("span", null, "Blue = forecast too low · red = too high"));
    }
    var n = el("span"); n.appendChild(el("i", { class: "hollow" })); n.appendChild(document.createTextNode("No forecast")); more.appendChild(n);
    key.appendChild(more);
  }

  // ---------- timeline (the date bar) ----------
  function drawTimeline() {
    var box = $("timeline");
    box.innerHTML = "";
    var W = box.clientWidth, H = box.clientHeight, m = { l: 34, r: 8, t: 8, b: 22 };
    var heatH = 16, lineB = H - m.b - heatH - 6;
    var n = S.days.length, first = day(S.days[0].date).getTime(), last = day(S.days[n - 1].date).getTime();
    var lo = 20, hi = 110;
    function X(isoStr) { return m.l + (day(isoStr).getTime() - first) / Math.max(1, last - first) * (W - m.l - m.r); }
    function Y(v) { return m.t + (hi - v) / (hi - lo) * (lineB - m.t); }
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Timeline of the region's average real high, " + S.days[0].date + " to " + S.days[n - 1].date });
    box.appendChild(svg);

    [40, 70, 100].forEach(function (v) {
      svg.appendChild(svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid" }));
      var t = svgEl("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end", class: "tick" });
      t.textContent = v + (v === 100 ? "°F" : "");
      svg.appendChild(t);
    });
    // average real high, broken over gaps
    var d = "", prev = null;
    S.days.forEach(function (r) {
      var gap = prev && day(r.date) - day(prev.date) > DAY_MS;
      d += (d && !gap ? "L" : "M") + X(r.date).toFixed(1) + " " + Y(r.mean_high_f).toFixed(1);
      prev = r;
    });
    svg.appendChild(svgEl("path", { d: d, class: "tl-line" }));
    // heat days: share of stations at 95 °F+, as small bars under the line
    var bw = Math.max(1, (W - m.l - m.r) / Math.max(1, (last - first) / DAY_MS));
    S.days.forEach(function (r) {
      if (!r.heat_days) return;
      var h = heatH * r.heat_days / r.reporting;
      svg.appendChild(svgEl("rect", { x: X(r.date) - bw / 2, y: lineB + 6 + heatH - h, width: bw, height: h, class: "tl-heat" }));
    });
    var hl = svgEl("text", { x: m.l - 6, y: lineB + 6 + heatH, "text-anchor": "end", class: "tick" });
    hl.textContent = "Heat";
    svg.appendChild(hl);
    // year labels
    for (var y = day(S.days[0].date).getUTCFullYear(); y <= day(S.days[n - 1].date).getUTCFullYear(); y++) {
      var jan = y + "-01-01";
      if (day(jan).getTime() < first) continue;
      var xx = X(jan);
      svg.appendChild(svgEl("line", { x1: xx, x2: xx, y1: m.t, y2: H - m.b + 4, class: "baseline" }));
      var t2 = svgEl("text", { x: xx + 4, y: H - 6, class: "tick" });
      t2.textContent = String(y);
      svg.appendChild(t2);
    }
    // selected day
    var sx = X(curDate());
    svg.appendChild(svgEl("line", { x1: sx, x2: sx, y1: m.t - 4, y2: H - m.b, class: "tl-sel" }));
    svg.appendChild(svgEl("circle", { cx: sx, cy: Y(S.days[S.di].mean_high_f), r: 5, class: "tl-dot" }));

    // hover + click/drag to choose a day
    var hover = svgEl("line", { y1: m.t, y2: H - m.b, class: "cross", visibility: "hidden" });
    svg.appendChild(hover);
    var tip = el("div", { class: "tipbox" });
    box.appendChild(tip);
    var hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent", class: "hit pick" });
    svg.appendChild(hit);
    function nearest(clientX) {
      var px = clientX - svg.getBoundingClientRect().left;
      var t = first + (px - m.l) / (W - m.l - m.r) * (last - first);
      return nearestIndex(iso(new Date(Math.max(first, Math.min(last, t)))));
    }
    hit.addEventListener("mousemove", function (e) {
      var i = nearest(e.clientX), r = S.days[i], x = X(r.date);
      hover.setAttribute("x1", x); hover.setAttribute("x2", x); hover.setAttribute("visibility", "visible");
      tipRows(tip, fmtLong(r.date), [["Average real high", Math.round(r.mean_high_f) + " °F"],
        ["Heat days", r.heat_days + " of " + r.reporting + " stations"], ["Average miss", r.mean_abs_miss_f.toFixed(1) + " °F"]]);
      placeTip(tip, box, x, 0);
      if (S.dragging) setDay(i);
    });
    hit.addEventListener("mouseleave", function () { hover.setAttribute("visibility", "hidden"); tip.style.display = "none"; });
    hit.addEventListener("mousedown", function (e) { S.dragging = true; stopPlay(); setDay(nearest(e.clientX)); });
    hit.addEventListener("touchstart", function (e) { stopPlay(); setDay(nearest(e.touches[0].clientX)); }, { passive: true });
    hit.addEventListener("touchmove", function (e) { setDay(nearest(e.touches[0].clientX)); }, { passive: true });
  }
  function nearestIndex(target) {
    if (S.dayIndex[target] != null) return S.dayIndex[target];
    var t = day(target).getTime(), best = 0, bd = Infinity;
    S.days.forEach(function (r, i) { var dd = Math.abs(day(r.date).getTime() - t); if (dd < bd) { bd = dd; best = i; } });
    return best;
  }

  function drawNotable(list) {
    var box = $("notable");
    box.innerHTML = "";
    box.appendChild(el("span", { class: "notable-label" }, "Jump to"));
    list.forEach(function (n) {
      var b = el("button", { type: "button", class: "chip" });
      b.appendChild(el("b", null, n.title));
      b.appendChild(el("span", null, fmtLong(n.date) + " · " + n.detail));
      b.addEventListener("click", function () { stopPlay(); setDay(nearestIndex(n.date)); });
      box.appendChild(b);
    });
  }

  // ---------- choosing a day / station ----------
  function setDay(i) {
    i = Math.max(0, Math.min(S.days.length - 1, i));
    if (i === S.di) return;
    S.di = i;
    render();
  }
  function selectStation(sid) {
    if (!S.byId[sid]) return;
    S.station = sid;
    render();
    markTableRow(true);
  }
  function setMode(mode) {
    S.mode = mode;
    document.querySelectorAll(".seg button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.mode === mode)); });
    drawMapKey();
    if (map) refreshMarkers();
    if (S.days.length) updateUrl();
  }
  function updateUrl() {
    var u = new URL(location.href);
    u.pathname = PATHS[S.view];
    u.searchParams.set("date", curDate());
    u.searchParams.set("station", S.station);
    u.searchParams.set("mode", S.mode);
    history.replaceState(null, "", u);
  }
  function render() {
    var dte = curDate(), r = S.days[S.di];
    $("tb-date").textContent = fmtFull(dte);
    $("tb-sub").textContent = r.reporting + (r.reporting === 1 ? " station" : " stations") + " reported · region average real high " + Math.round(r.mean_high_f) +
      " °F · " + (r.heat_days ? r.heat_days + " heat days, " + r.caught + " caught" : "no heat days") +
      " · average miss " + r.mean_abs_miss_f.toFixed(1) + " °F";
    $("prev-day").disabled = S.di === 0;
    $("next-day").disabled = S.di === S.days.length - 1;
    $("station-select").value = S.station;
    // Only the page on screen is drawn (hidden charts have no width to draw into)
    if (S.view === "forecast") { refreshMarkers(); drawDetails(); drawAsk(); }
    if (S.view === "lookback") { drawTimeline(); drawDayTable(); drawWindow(); }
    if (S.view === "accuracy") { drawWindow(); }
    updateUrl();
  }

  // ---------- pages ----------
  function showView(view, push) {
    if (!PATHS[view]) view = "forecast";
    stopPlay();
    S.view = view;
    document.body.dataset.view = view;
    document.querySelectorAll("main.view").forEach(function (m) { m.hidden = m.dataset.view !== view; });
    document.querySelectorAll(".tabs a").forEach(function (a) {
      if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    if (push) history.pushState(null, "", PATHS[view] + location.search);
    if (view === "forecast" && map) { map.invalidateSize(); fitRing(); }
    if (S.days.length) { render(); if (view === "lookback") markTableRow(true); }
  }
  function setupTabs() {
    document.querySelectorAll(".tabs a").forEach(function (a) {
      a.addEventListener("click", function (e) {
        if (e.metaKey || e.ctrlKey || e.shiftKey) return;   // let "open in new tab" work
        e.preventDefault();
        showView(a.dataset.view, true);
        window.scrollTo(0, 0);
      });
    });
    window.addEventListener("popstate", function () { showView(VIEWS[location.pathname] || "forecast", false); });
  }
  function fillStationSelect() {
    var sel = $("station-select");
    sel.innerHTML = "";
    S.stations.forEach(function (s) {
      sel.appendChild(el("option", { value: s.station_id }, s.station_name + " · " + Math.round(s.miles_from_lubbock) + " mi"));
    });
    sel.addEventListener("change", function () { stopPlay(); selectStation(sel.value); });
  }

  // ---------- play ----------
  function play() {
    if (S.playing) { stopPlay(); return; }
    if (S.di >= S.days.length - 1) S.di = 0;
    $("play").textContent = "Pause";
    $("play").setAttribute("aria-pressed", "true");
    S.playing = setInterval(function () {
      if (S.di >= S.days.length - 1) { stopPlay(); return; }
      setDay(S.di + 1);
    }, PLAY_MS);
  }
  function stopPlay() {
    if (!S.playing) return;
    clearInterval(S.playing);
    S.playing = null;
    $("play").textContent = "Play";
    $("play").setAttribute("aria-pressed", "false");
  }

  // ---------- selected station on the chosen day ----------
  function drawDetails() {
    var s = S.byId[S.station], d = $("details"), dte = curDate(), r = rowFor(S.station, dte);
    d.innerHTML = "";
    d.appendChild(el("h2", null, s.station_name));
    d.appendChild(el("p", { class: "meta" }, Math.round(s.miles_from_lubbock) + " mi from Lubbock · records since " + s.first_date.slice(0, 4)));
    var more = el("p", { class: "more" });
    var go = el("a", { href: PATHS.lookback }, "See the days around it →");
    go.addEventListener("click", function (e) { e.preventDefault(); showView("lookback", true); window.scrollTo(0, 0); });
    more.appendChild(go);
    if (!r) {
      d.appendChild(el("p", { class: "nodata" }, "No forecast for this station on " + fmtLong(dte) + ": its record is missing highs or lows around that day."));
      return;
    }
    var figs = el("div", { class: "figs" });
    function fig(label, value, unit, cls, small) {
      var f = el("div", { class: "fig" });
      f.appendChild(el("p", { class: "fig-label" }, label));
      var v = el("p", { class: "fig-value " + cls });
      v.appendChild(el("span", { class: "bar-sw", "aria-hidden": "true" }));
      v.appendChild(document.createTextNode(value));
      v.appendChild(el("span", { class: "unit" }, unit));
      f.appendChild(v);
      f.appendChild(el("p", { class: "fig-small" }, small));
      figs.appendChild(f);
    }
    fig("Model said", String(Math.round(r.forecast)), "°F", tempClass(r.forecast), "forecast made the day before");
    fig("Really was", String(Math.round(r.real)), "°F", tempClass(r.real), "measured high");
    fig("Off by", signed(r.miss), "°F", missClass(r.miss), r.miss > 0 ? "forecast too high" : r.miss < 0 ? "forecast too low" : "spot on");
    d.appendChild(figs);

    var o = outcome(r), text = {
      caught: "Heat day caught: it hit " + Math.round(r.real) + " °F and the forecast was over the " + S.heatLine + " °F heat line",
      missed: "Heat day missed: it hit " + Math.round(r.real) + " °F but the forecast stayed under " + S.heatLine + " °F",
      false_alarm: "False heat alarm: forecast over " + S.heatLine + " °F, but it only reached " + Math.round(r.real) + " °F",
      none: "Not a heat day (under " + S.heatDay + " °F), and no heat alarm"
    }[o];
    var line = el("p", { class: "outcome o-" + o });
    line.appendChild(sunIcon(18, o === "caught" || o === "missed"));
    line.appendChild(document.createTextNode(text));
    d.appendChild(line);
    d.appendChild(more);
  }

  // ---------- table: all stations on the chosen day ----------
  var SORTS = {
    name: function (s) { return s.station_name; },
    miles: function (s) { return s.miles_from_lubbock; },
    forecast: function (s, r) { return r ? r.forecast : -Infinity; },
    real: function (s, r) { return r ? r.real : -Infinity; },
    miss: function (s, r) { return r ? Math.abs(r.miss) : -Infinity; }
  };
  function drawDayTable() {
    var dte = curDate(), key = S.sort.key, dir = S.sort.dir;
    var rows = S.stations.map(function (s) { return { s: s, r: rowFor(s.station_id, dte) }; });
    rows.sort(function (a, b) {
      if (!a.r !== !b.r) return a.r ? -1 : 1;           // stations without a forecast go last
      var x = SORTS[key](a.s, a.r), y = SORTS[key](b.s, b.r);
      return x < y ? -dir : x > y ? dir : a.s.miles_from_lubbock - b.s.miles_from_lubbock;
    });
    var tb = document.querySelector("#stations tbody");
    tb.innerHTML = "";
    rows.forEach(function (x) {
      var s = x.s, r = x.r;
      var tr = el("tr", { tabindex: "0", "data-id": s.station_id, "aria-selected": String(s.station_id === S.station) });
      tr.appendChild(el("td", null, s.station_name));
      tr.appendChild(el("td", { class: "num dim" }, String(Math.round(s.miles_from_lubbock))));
      function cell(v, cls) {
        var td = el("td", { class: "num" });
        if (v == null) { td.textContent = "–"; td.className += " dim"; return td; }
        td.appendChild(el("span", { class: "sw " + cls, "aria-hidden": "true" }));
        td.appendChild(document.createTextNode(v));
        return td;
      }
      tr.appendChild(cell(r ? Math.round(r.forecast) + " °F" : null, r && tempClass(r.forecast)));
      tr.appendChild(cell(r ? Math.round(r.real) + " °F" : null, r && tempClass(r.real)));
      tr.appendChild(cell(r ? signed(r.miss) : null, r && missClass(r.miss)));
      var o = r ? outcome(r) : null, oc = el("td", { class: "o-cell o-" + (o || "none") });
      oc.textContent = r ? ({ caught: "Caught", missed: "Missed", false_alarm: "False alarm" }[o] || "") : "No forecast";
      tr.appendChild(oc);
      tr.addEventListener("click", function () { selectStation(s.station_id); });
      tr.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectStation(s.station_id); } });
      tb.appendChild(tr);
    });
    document.querySelectorAll("#stations th button").forEach(function (b) {
      if (b.dataset.sort === key) b.setAttribute("aria-sort", dir === 1 ? "ascending" : "descending");
      else b.removeAttribute("aria-sort");
    });
  }
  function setupSorting() {
    document.querySelectorAll("#stations th button").forEach(function (b) {
      b.addEventListener("click", function () {
        var k = b.dataset.sort;
        S.sort = { key: k, dir: S.sort.key === k ? -S.sort.dir : (k === "name" || k === "miles" ? 1 : -1) };
        drawDayTable();
      });
    });
  }
  function markTableRow(scroll) {
    var tr = document.querySelector('#stations tbody tr[data-id="' + S.station + '"]');
    if (!tr || !scroll) return;
    var wrap = tr.closest(".table-wrap");
    if (tr.offsetTop < wrap.scrollTop + 40 || tr.offsetTop + tr.offsetHeight > wrap.scrollTop + wrap.clientHeight) {
      wrap.scrollTop = tr.offsetTop - wrap.clientHeight / 2;
    }
  }

  // ---------- chart + calendar: the station around the chosen day ----------
  function windowRows() {
    // 91 days around the chosen day, slid so it stays inside the test years
    var first = dayNum(S.days[0].date), last = dayNum(S.days[S.days.length - 1].date);
    var a = Math.max(first, Math.min(dayNum(curDate()) - WINDOW, last - 2 * WINDOW)), out = [];
    for (var n = a; n <= Math.min(last, a + 2 * WINDOW); n++) {
      var r = S.data[S.station] && S.data[S.station][n];
      out.push({ date: isoFromNum(n), r: r ? { forecast: r[0], real: r[1], miss: Math.round((r[0] - r[1]) * 10) / 10 } : null });
    }
    return out;
  }
  function drawWindow() {
    if (!S.days.length) return;
    var all = windowRows(), rows = all.filter(function (x) { return x.r; });
    var s = S.byId[S.station], span = fmtLong(all[0].date) + " to " + fmtLong(all[all.length - 1].date);
    if (S.view === "lookback") {
      $("chart-sub").textContent = s.station_name + " · " + span + " · the chosen day is marked · click any day to jump to it";
      drawChart(all, rows);
      drawStats(rows, "stats");
    } else {
      chartHover = null;
      $("miss-sub").textContent = s.station_name + " · " + span + ". One square per day; the chosen day is outlined. Pale = within 2 °F, darkest = off by 9 °F or more. Click a square to choose that day.";
      drawMiss(all);
      drawStats(rows, "miss-stats");
      drawChartTable(rows);
    }
  }

  function drawChart(all, rows) {
    var box = $("chart");
    box.innerHTML = "";
    var W = box.clientWidth, H = box.clientHeight;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Forecast versus real high around " + fmtLong(curDate()) });
    box.appendChild(svg);
    if (!rows.length) {
      var t0 = svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty" });
      t0.textContent = "No forecasts for this station around this day";
      svg.appendChild(t0);
      chartHover = null;
      return;
    }
    var narrow = W < 560, m = { l: 34, r: narrow ? 12 : 74, t: 24, b: 26 };
    var x0 = day(all[0].date).getTime(), x1 = day(all[all.length - 1].date).getTime();
    var vals = [S.heatLine];
    rows.forEach(function (x) { vals.push(x.r.forecast, x.r.real); });
    var lo = Math.floor((Math.min.apply(null, vals) - 1) / 10) * 10, hi = Math.ceil((Math.max.apply(null, vals) + 1) / 10) * 10;
    function X(d) { return m.l + (day(d).getTime() - x0) / (x1 - x0) * (W - m.l - m.r); }
    function Y(v) { return m.t + (hi - v) / (hi - lo) * (H - m.t - m.b); }
    var step = hi - lo > 60 ? 20 : 10, ticks = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
    // heat-day bands first, so they sit behind everything (back-to-back days merged)
    var dayW = (W - m.l - m.r) / ((x1 - x0) / DAY_MS), run = null;
    function closeRun() {
      if (!run) return;
      var a = Math.max(m.l, run.a - dayW / 2), b = Math.min(W - m.r, run.b + dayW / 2);
      svg.appendChild(svgEl("rect", { x: a, y: m.t, width: b - a, height: H - m.t - m.b, class: "heatband" }));
      run = null;
    }
    all.forEach(function (x) {
      var hot = x.r && x.r.real >= S.heatDay, px = X(x.date);
      if (hot && run) run.b = px; else { closeRun(); if (hot) run = { a: px, b: px }; }
    });
    closeRun();
    ticks.forEach(function (v, k) {
      svg.appendChild(svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid" }));
      var t = svgEl("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", class: "tick" });
      t.textContent = v + (k === ticks.length - 1 ? "°F" : "");
      svg.appendChild(t);
    });
    svg.appendChild(svgEl("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "baseline" }));
    // month ticks
    var d = new Date(x0); d.setUTCDate(1); d.setUTCMonth(d.getUTCMonth() + 1);
    for (; d.getTime() <= x1; d.setUTCMonth(d.getUTCMonth() + 1)) {
      var xx = X(iso(d));
      svg.appendChild(svgEl("line", { x1: xx, x2: xx, y1: H - m.b, y2: H - m.b + 4, class: "baseline" }));
      var tx = svgEl("text", { x: xx, y: H - 8, "text-anchor": "middle", class: "tick" });
      tx.textContent = d.toLocaleDateString("en-US", { month: "short", timeZone: "UTC" }) + (d.getUTCMonth() === 0 ? " " + d.getUTCFullYear() : "");
      svg.appendChild(tx);
    }
    // heat line
    var heatY = Y(S.heatLine);
    svg.appendChild(svgEl("line", { x1: m.l, x2: W - m.r, y1: heatY, y2: heatY, class: "heatline" }));
    if (!narrow) { var hl = svgEl("text", { x: W - m.r + 10, y: heatY + 4, class: "heatlabel" }); hl.textContent = "Heat line"; svg.appendChild(hl); }
    // chosen day marker
    var cx = X(curDate());
    svg.appendChild(svgEl("line", { x1: cx, x2: cx, y1: m.t - 6, y2: H - m.b, class: "sel-line" }));
    var lab = svgEl("text", { x: cx, y: m.t - 10, "text-anchor": "middle", class: "sel-label" });
    lab.textContent = fmtShort(curDate());
    svg.appendChild(lab);
    // real high line (broken over gaps) + forecast dots
    var path = "", prev = false;
    all.forEach(function (x) {
      if (!x.r) { prev = false; return; }
      path += (prev ? "L" : "M") + X(x.date).toFixed(1) + " " + Y(x.r.real).toFixed(1);
      prev = true;
    });
    svg.appendChild(svgEl("path", { d: path, class: "actual" }));
    rows.forEach(function (x) {
      var on = x.date === curDate();
      svg.appendChild(svgEl("circle", { cx: X(x.date), cy: Y(x.r.forecast), r: on ? 6 : 4, class: "fc-dot" }));
    });
    var last = rows[rows.length - 1];
    var ya = Y(last.r.real), yf = Y(last.r.forecast);
    if (!narrow && last.date === all[all.length - 1].date && Math.abs(ya - yf) >= 14 && Math.abs(ya - heatY) >= 14 && Math.abs(yf - heatY) >= 14) {
      [["Real high", ya], ["Forecast", yf]].forEach(function (p) {
        var t = svgEl("text", { x: W - m.r + 10, y: p[1] + 4, class: "endlabel" }); t.textContent = p[0]; svg.appendChild(t);
      });
    }
    // hover + click
    var cross = svgEl("line", { y1: m.t, y2: H - m.b, class: "cross", visibility: "hidden" });
    var actDot = svgEl("circle", { r: 4, class: "act-dot", visibility: "hidden" });
    svg.appendChild(cross); svg.appendChild(actDot);
    var tip = el("div", { class: "tipbox" });
    box.appendChild(tip);
    var hit = svgEl("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent", class: "hit pick" });
    svg.appendChild(hit);
    function nearestRow(px) {
      var best = null, bd = Infinity;
      rows.forEach(function (x) { var dd = Math.abs(X(x.date) - px); if (dd < bd) { bd = dd; best = x; } });
      return best;
    }
    function show(x) {
      var px = X(x.date);
      cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
      actDot.setAttribute("cx", px); actDot.setAttribute("cy", Y(x.r.real)); actDot.setAttribute("visibility", "visible");
      tipRows(tip, fmtLong(x.date), [["Real high", x.r.real.toFixed(1) + " °F"], ["Forecast", x.r.forecast.toFixed(1) + " °F"], ["Miss", signed(x.r.miss) + " °F"]]);
      placeTip(tip, box, px, m.t);
    }
    function hide() { cross.setAttribute("visibility", "hidden"); actDot.setAttribute("visibility", "hidden"); tip.style.display = "none"; }
    chartHover = function (dte) { var x = rows.filter(function (y) { return y.date === dte; })[0]; if (x) show(x); else hide(); };
    hit.addEventListener("mousemove", function (e) { show(nearestRow(e.clientX - svg.getBoundingClientRect().left)); });
    hit.addEventListener("mouseleave", hide);
    hit.addEventListener("click", function (e) { stopPlay(); setDay(nearestIndex(nearestRow(e.clientX - svg.getBoundingClientRect().left).date)); });
  }

  function drawStats(rows, id) {
    var dl = $(id);
    dl.innerHTML = "";
    if (!rows.length) return;
    var miss = rows.map(function (x) { return Math.abs(x.r.miss); });
    var avg = miss.reduce(function (a, b) { return a + b; }, 0) / miss.length, worst = 0;
    miss.forEach(function (v, i) { if (v > miss[worst]) worst = i; });
    var hot = rows.filter(function (x) { return x.r.real >= S.heatDay; });
    var caught = hot.filter(function (x) { return x.r.forecast >= S.heatLine; }).length;
    var alarms = rows.filter(function (x) { return x.r.real < S.heatDay && x.r.forecast >= S.heatLine; }).length;
    [["Average miss", avg.toFixed(1) + " °F", "over these " + rows.length + " days"],
     ["Heat days caught", hot.length ? caught + " of " + hot.length : "None", hot.length ? "days at 95 °F or more" : "no days at 95 °F or more"],
     ["False heat alarms", String(alarms), "forecast over " + S.heatLine + " °F, real under 95"],
     ["Biggest miss", miss[worst].toFixed(1) + " °F", fmtShort(rows[worst].date)]].forEach(function (it) {
      var wrap = el("div");
      wrap.appendChild(el("dt", null, it[0]));
      var dd = el("dd", null, it[1]);
      dd.appendChild(el("small", null, it[2]));
      wrap.appendChild(dd);
      dl.appendChild(wrap);
    });
  }

  function drawMiss(all) {
    var box = $("miss");
    box.innerHTML = "";
    var narrow = box.clientWidth < 700, perRow = narrow ? 31 : all.length;
    var grid = el("div", { class: "miss-grid" });
    grid.style.gridTemplateColumns = "repeat(" + perRow + ", minmax(0, 1fr))";
    var tip = el("div", { class: "tipbox" });
    all.forEach(function (x) {
      var cell = el("div", { class: "cell " + (x.r ? missClass(x.r.miss) : "gap") + (x.date === curDate() ? " on" : "") });
      if (x.r) {
        cell.setAttribute("aria-label", fmtLong(x.date) + ": off by " + signed(x.r.miss));
        cell.addEventListener("mouseenter", function () {
          tipRows(tip, fmtLong(x.date), [["Real high", x.r.real.toFixed(1) + " °F"], ["Forecast", x.r.forecast.toFixed(1) + " °F"], ["Miss", signed(x.r.miss) + " °F"]]);
          placeTip(tip, box, cell.offsetLeft + cell.offsetWidth / 2, cell.offsetTop + cell.offsetHeight + 8);
          if (chartHover) chartHover(x.date);
        });
        cell.addEventListener("mouseleave", function () { tip.style.display = "none"; if (chartHover) chartHover(null); });
        cell.addEventListener("click", function () { stopPlay(); setDay(nearestIndex(x.date)); });
      }
      grid.appendChild(cell);
    });
    box.appendChild(grid);
    box.appendChild(tip);
    if (!narrow) {
      var months = el("div", { class: "miss-months" });
      all.forEach(function (x, i) {
        if (x.date.slice(8) === "01") {
          var lab = el("span", null, fmtMY(x.date));
          lab.style.left = (i / all.length * 100) + "%";
          months.appendChild(lab);
        }
      });
      box.appendChild(months);
    }
  }

  function drawChartTable(rows) {
    var box = $("chart-table");
    box.innerHTML = "";
    var cols = el("div", { class: "cols" }), per = Math.ceil(rows.length / 3);
    for (var k = 0; k < 3; k++) {
      var part = rows.slice(k * per, (k + 1) * per);
      if (!part.length) continue;
      var t = el("table"), hr = el("tr");
      ["Day", "Real", "Forecast", "Miss"].forEach(function (c) { hr.appendChild(el("th", { scope: "col" }, c)); });
      var th = el("thead"); th.appendChild(hr); t.appendChild(th);
      var tb = el("tbody");
      part.forEach(function (x) {
        var tr = el("tr");
        [fmtLong(x.date), x.r.real.toFixed(1) + " °F", x.r.forecast.toFixed(1) + " °F", signed(x.r.miss) + " °F"].forEach(function (v) { tr.appendChild(el("td", null, v)); });
        tb.appendChild(tr);
      });
      t.appendChild(tb);
      cols.appendChild(t);
    }
    box.appendChild(cols);
  }

  // ---------- Ask the crop guides (Forecast page) ----------
  // Talks about the forecast on screen: the chosen day's forecast, made the day before.
  // So /ask gets the day before the chosen day as "today".
  var ASK = { key: null, seq: 0, busy: false };
  function askToday() { return iso(new Date(day(curDate()).getTime() - DAY_MS)); }
  function setAskEnabled(on) {
    $("ask-input").disabled = !on;
    $("ask-button").disabled = !on || ASK.busy;
    document.querySelectorAll("#ask-examples button").forEach(function (b) { b.disabled = !on || ASK.busy; });
  }
  function drawAsk() {
    var s = S.byId[S.station], dte = curDate(), r = rowFor(S.station, dte), key = S.station + "|" + dte;
    $("ask-context").textContent = r
      ? "About " + s.station_name + "'s forecast for " + fmtLong(dte) + ": " + Math.round(r.forecast) + " °F, made the day before."
      : "No forecast for this station on this day, so there is nothing to ask about.";
    if (key !== ASK.key) {        // never leave an answer next to a different forecast
      ASK.key = key;
      ASK.seq++;
      ASK.busy = false;
      $("ask-button").textContent = "Ask";
      showGuides();
    }
    setAskEnabled(!!r);
  }
  function showGuides() {
    var out = $("ask-out");
    out.innerHTML = "";
    if (!S.guides.length) return;
    out.appendChild(el("p", { class: "ask-how" }, "Your question is matched to passages in these 6 guides, then Claude Haiku writes a short answer from them, with sources."));
    var ul = el("ul", { class: "guides" });
    S.guides.forEach(function (g) {
      var li = el("li");
      li.appendChild(el("span", { class: "crop" }, g.crop));
      li.appendChild(el("a", { href: g.url, target: "_blank", rel: "noopener" }, g.title));
      li.appendChild(el("span", { class: "pub" }, g.publisher + ", " + g.year));
      ul.appendChild(li);
    });
    out.appendChild(ul);
  }
  function askFailed(seq, q, message) {
    if (seq !== ASK.seq) return;
    var out = $("ask-out");
    out.innerHTML = "";
    out.appendChild(el("p", { class: "ask-q" }, q));
    out.appendChild(el("p", { class: "error" }, message));
    var b = el("button", { type: "button", class: "retry" }, "Try again");
    b.addEventListener("click", function () { askQuestion(q); });
    out.appendChild(b);
  }
  function askQuestion(q) {
    q = (q || "").replace(/\s+/g, " ").trim();
    if (!q) { $("ask-input").focus(); return; }
    var out = $("ask-out"), seq = ++ASK.seq;
    ASK.busy = true;
    $("ask-button").textContent = "Asking…";
    setAskEnabled(true);
    out.innerHTML = "";
    out.appendChild(el("p", { class: "ask-q" }, q));
    out.appendChild(el("p", { class: "ask-wait" }, "Reading the guides…"));
    fetch("/ask", { method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ question: q, station: S.station, date: askToday() }) })
      .then(function (res) {
        return res.json().catch(function () { return {}; }).then(function (j) {
          if (seq !== ASK.seq) return;            // the station or day changed while waiting
          if (res.ok) { showAnswer(q, j); return; }
          askFailed(seq, q, typeof j.detail === "string" ? j.detail
            : res.status === 503 ? "The question assistant is not available right now." : "Something went wrong. Please try again.");
        });
      }, function () { askFailed(seq, q, "Could not reach the server. Please try again."); })
      .then(function () {
        if (seq !== ASK.seq) return;
        ASK.busy = false;
        $("ask-button").textContent = "Ask";
        setAskEnabled(!!rowFor(S.station, curDate()));
      });
  }
  function showAnswer(q, j) {
    var out = $("ask-out");
    out.innerHTML = "";
    out.appendChild(el("p", { class: "ask-q" }, q));
    // each guide once, with the excerpt numbers that came from it
    var groups = [], byUrl = {}, groupOf = {}, cited = {};
    j.sources.forEach(function (s) {
      if (byUrl[s.url] == null) { byUrl[s.url] = groups.length; groups.push({ s: s, nums: [] }); }
      groups[byUrl[s.url]].nums.push(s.n);
      groupOf[s.n] = byUrl[s.url];
    });
    function mark(g, on) { var li = $("src-" + g); if (li) li.classList.toggle("lit", on); }
    var p = el("p", { class: "ask-answer" });
    j.answer.split(/(\[\d+\])/).forEach(function (part) {
      var m = part.match(/^\[(\d+)\]$/);
      if (!m || groupOf[m[1]] == null) { p.appendChild(document.createTextNode(part)); return; }
      var g = groupOf[m[1]];
      cited[g] = true;
      var a = el("a", { href: "#src-" + g, class: "cite" }, m[0]);
      a.addEventListener("mouseenter", function () { mark(g, true); });
      a.addEventListener("mouseleave", function () { mark(g, false); });
      a.addEventListener("focus", function () { mark(g, true); });
      a.addEventListener("blur", function () { mark(g, false); });
      p.appendChild(a);
    });
    out.appendChild(p);
    out.appendChild(el("p", { class: "src-title" }, "Sources"));
    var ul = el("ul", { class: "sources" });
    groups.forEach(function (gr, g) {
      var li = el("li", { id: "src-" + g, class: cited[g] ? "" : "uncited" });
      li.appendChild(el("span", { class: "nums" }, gr.nums.map(function (n) { return "[" + n + "]"; }).join(" ")));
      li.appendChild(el("a", { href: gr.s.url, target: "_blank", rel: "noopener" }, gr.s.title));
      li.appendChild(el("span", { class: "pub" }, gr.s.publisher + ", " + gr.s.year));
      ul.appendChild(li);
    });
    out.appendChild(ul);
    out.appendChild(el("p", { class: "ask-note" }, "AI answer from the guides, not advice. The forecast is usually within about 6 °F."));
  }
  function setupAsk() {
    var input = $("ask-input"), count = $("ask-count");
    $("ask-form").addEventListener("submit", function (e) { e.preventDefault(); if (!ASK.busy) askQuestion(input.value); });
    input.addEventListener("input", function () {
      count.hidden = input.value.length < 250;
      count.textContent = input.value.length + " / 300 characters";
    });
    document.querySelectorAll("#ask-examples button").forEach(function (b) {
      b.addEventListener("click", function () { if (ASK.busy) return; input.value = b.textContent; askQuestion(b.textContent); });
    });
  }

  // ---------- start ----------
  function load() {
    $("details").innerHTML = '<p class="muted">Loading every forecast…</p>';
    Promise.all([getJSON("/stations"), getJSON("/timeline"), getJSON("/notable"), getJSON("/test-forecasts"), getJSON("/static/data/counties.geojson"),
                 getJSON("/guides").catch(function () { return []; })])
      .then(function (res) {
        S.stations = res[0];
        S.stations.forEach(function (s) { S.byId[s.station_id] = s; });
        S.days = res[1].days;
        S.days.forEach(function (r, i) { S.dayIndex[r.date] = i; });
        S.heatLine = res[1].heat_line_f;
        S.heatDay = res[1].heat_day_f;
        S.start = res[3].start;
        Object.keys(res[3].stations).forEach(function (sid) {
          var m = {};
          res[3].stations[sid].forEach(function (r) { m[r[0]] = [r[1], r[2]]; });
          S.data[sid] = m;
        });
        $("bar-note").textContent = "What the model forecast for 33 stations around Lubbock, next to what really happened, every day from " +
          fmtMY(S.days[0].date) + " to " + fmtMY(S.days[S.days.length - 1].date) + ".";

        var q = new URLSearchParams(location.search);
        var qs = (q.get("station") || "").toUpperCase();
        if (S.byId[qs]) S.station = qs;
        S.latest = S.days.length - 1;
        while (S.latest > 0 && S.days[S.latest].reporting < MIN_REPORTING) S.latest--;
        S.di = q.get("date") ? nearestIndex(q.get("date")) : S.latest;

        S.guides = res[5];
        S.view = VIEWS[location.pathname] || "forecast";   // read before anything rewrites the address
        fillStationSelect();
        setupMap(res[4]);
        addMarkers();
        drawNotable(res[2]);
        setMode(q.get("mode") === "miss" ? "miss" : "real");
        showView(S.view, false);
      })
      .catch(function (err) {
        console.error(err);
        var d = $("details");
        d.innerHTML = "";
        d.appendChild(el("p", { class: "error" }, "Could not load the forecasts."));
        var b = el("button", { type: "button", class: "retry" }, "Retry");
        b.addEventListener("click", function () { location.reload(); });
        d.appendChild(b);
      });
  }

  function setupControls() {
    $("prev-day").addEventListener("click", function () { stopPlay(); setDay(S.di - 1); });
    $("next-day").addEventListener("click", function () { stopPlay(); setDay(S.di + 1); });
    $("play").addEventListener("click", play);
    $("latest").addEventListener("click", function () { stopPlay(); setDay(S.latest); });
    document.querySelectorAll(".seg button").forEach(function (b) { b.addEventListener("click", function () { setMode(b.dataset.mode); }); });
    window.addEventListener("mouseup", function () { S.dragging = false; });
    document.addEventListener("keydown", function (e) {
      if (!S.days.length || (e.target.closest && e.target.closest("input, textarea, select"))) return;
      if (e.key === "ArrowLeft") { stopPlay(); setDay(S.di - 1); e.preventDefault(); }
      if (e.key === "ArrowRight") { stopPlay(); setDay(S.di + 1); e.preventDefault(); }
    });
    var t;
    window.addEventListener("resize", function () {
      clearTimeout(t);
      t = setTimeout(function () { if (S.days.length && S.view !== "forecast") render(); }, 120);
    });
  }

  setupTheme();
  setupTabs();
  setupSorting();
  setupControls();
  setupAsk();
  load();
})();
