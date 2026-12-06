// 大安借還預報：讀 data 分支上的預測檔，提供「我要借車（空站）／我要還車（滿站）」雙模式，
// 含互動風險篩選、兩區即時對比、高風險前 5 站快顯、站點詳情抽屜、附近 400m 推薦替代站、
// 常用站收藏與深淺色主題切換。
(function () {
  "use strict";

  var LOCAL = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
  var DATA_BASE = LOCAL
    ? "dev-data/"
    : "https://raw.githubusercontent.com/Bryant0909/youbike-forecast/data/predictions/";
  var REFRESH_MS = 150 * 1000;     // 2.5 分鐘重新讀一次
  var STALE_WARN_MIN = 12;
  var STALE_BAD_MIN = 20;
  var MID_PROB = 0.2;
  var ALT_RADIUS_KM = 0.4;         // 附近推薦替代站搜尋半徑（400 公尺）
  var FAV_KEY = "youbike_fav_stations_v1";
  var THEME_KEY = "youbike_theme_v1";

  var MODE_CFG = {
    borrow: {
      tagline: "大安區與臺大校區的 YouBike 站，<strong>30 分鐘後</strong>會不會借不到車（剩 1 台以下）",
      labels: { high: "很可能借不到", mid: "可能借不到", low: "應該借得到" },
      short: "借不到",
      sortCount: "車最少",
      topTitle: "目前借不到風險最高前 5 站",
      altTitle: "附近 400m 推薦借車站",
      unit: "台",
      stockLabel: "車",
    },
    return: {
      tagline: "大安區與臺大校區的 YouBike 站，<strong>30 分鐘後</strong>會不會滿站還不了車（空位剩 1 格以下）",
      labels: { high: "很可能還不了", mid: "可能還不了", low: "應該還得到" },
      short: "還不了",
      sortCount: "空位少",
      topTitle: "目前滿站風險最高前 5 站",
      altTitle: "附近 400m 推薦還車站",
      unit: "空位",
      stockLabel: "空位",
    },
  };

  var state = {
    mode: "borrow",
    hasDock: false,
    stations: [],
    data: null,
    area: "all",
    riskFilter: null,   // null | "high" | "mid" | "low"
    sort: "risk",       // "risk" | "count" | "name" | "near"
    q: "",
    pos: null,
    active: null,
    favs: loadFavs(),
  };

  var map = null, markers = {}, fitted = false;
  var $ = function (id) { return document.getElementById(id); };
  var pct = function (p) { return p == null ? "—" : Math.round(p * 100) + "%"; };

  function loadFavs() {
    try {
      var raw = JSON.parse(localStorage.getItem(FAV_KEY) || "[]");
      return new Set(Array.isArray(raw) ? raw : []);
    } catch (_) { return new Set(); }
  }
  function saveFavs() {
    try { localStorage.setItem(FAV_KEY, JSON.stringify(Array.from(state.favs))); } catch (_) {}
  }

  function initTheme() {
    var saved = null;
    try { saved = localStorage.getItem(THEME_KEY); } catch (_) {}
    if (saved === "dark" || saved === "light") {
      document.documentElement.setAttribute("data-theme", saved);
    }
    updateThemeIcon();
  }
  function isDarkNow() {
    var attr = document.documentElement.getAttribute("data-theme");
    if (attr === "dark") return true;
    if (attr === "light") return false;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function updateThemeIcon() {
    var btn = $("theme-toggle");
    if (btn) btn.textContent = isDarkNow() ? "☀️" : "🌙";
  }

  function riskOf(prob, thr) {
    if (prob == null) return "low";
    if (prob >= thr) return "high";
    if (prob >= MID_PROB) return "mid";
    return "low";
  }

  function curProb(s) { return state.mode === "return" ? s.probFull : s.prob; }
  function curRisk(s) { return state.mode === "return" ? s.riskFull : s.risk; }
  function curStock(s) { return state.mode === "return" ? s.docks : s.bikes; }
  function curBefore(s) { return state.mode === "return" ? s.docksBefore : s.before; }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function distanceKm(a, b) {
    var R = 6371, toRad = Math.PI / 180;
    var dLat = (b.lat - a.lat) * toRad, dLon = (b.lon - a.lon) * toRad;
    var s = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
      Math.cos(a.lat * toRad) * Math.cos(b.lat * toRad) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
    return 2 * R * Math.asin(Math.sqrt(Math.min(1, s)));
  }

  // ---------- 讀資料 ----------
  function getJSON(name) {
    return fetch(DATA_BASE + name).then(function (r) {
      if (!r.ok) throw new Error(name + " " + r.status);
      return r.json();
    });
  }

  function load() {
    return Promise.all([getJSON("stations.json"), getJSON("latest.json")]).then(function (res) {
      var meta = {};
      res[0].forEach(function (m) { meta[m.id] = m; });
      var latest = res[1];
      var thr = latest.model.alert_threshold;
      var dockModel = latest.dock_model || null;
      var dockThr = dockModel ? dockModel.alert_threshold : 0.5;
      state.data = latest;
      state.hasDock = Boolean(dockModel);
      if (!state.hasDock && state.mode === "return") state.mode = "borrow";
      var tabRet = $("tab-return");
      if (tabRet) tabRet.disabled = !state.hasDock;

      state.stations = latest.stations.filter(function (s) { return meta[s.id]; }).map(function (s) {
        var m = meta[s.id];
        var probFull = s.prob_full == null ? null : s.prob_full;
        return {
          id: s.id, name: m.name, district: m.district, lat: m.lat, lon: m.lon,
          bikes: s.bikes, docks: s.docks, total: s.bikes + s.docks,
          before: s.bikes_30m_ago, docksBefore: s.docks_30m_ago == null ? null : s.docks_30m_ago,
          prob: s.prob, risk: riskOf(s.prob, thr),
          probFull: probFull, riskFull: riskOf(probFull, dockThr),
        };
      });
      render();
    }).catch(function (err) {
      console.error(err);
      setStatus("bad", "讀不到預測資料，稍後會自動重試");
    });
  }

  // ---------- 狀態列與文案 ----------
  function setStatus(level, text) {
    $("status-dot").className = "dot " + level;
    $("status-text").textContent = text;
  }

  function renderStatus() {
    if (!state.data) return;
    var t = new Date(state.data.data_time);
    var ageMin = Math.max(0, Math.round((Date.now() - t.getTime()) / 60000));
    var hhmm = t.toLocaleTimeString("zh-TW", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "Asia/Taipei" });
    var level = ageMin >= STALE_BAD_MIN ? "bad" : ageMin >= STALE_WARN_MIN ? "warn" : "ok";
    setStatus(level, "資料 " + hhmm + "（" + (ageMin <= 1 ? "剛剛" : ageMin + " 分前") + "）");
    $("stale").hidden = ageMin < STALE_BAD_MIN;
    $("stale-min").textContent = String(ageMin);
  }

  function renderModeLabels() {
    var cfg = MODE_CFG[state.mode];
    $("tagline").innerHTML = cfg.tagline;
    $("lbl-high").textContent = cfg.labels.high;
    $("lbl-mid").textContent = cfg.labels.mid;
    $("lbl-low").textContent = cfg.labels.low;
    $("leg-high").textContent = cfg.labels.high;
    $("leg-mid").textContent = cfg.labels.mid;
    $("leg-low").textContent = cfg.labels.low;
    $("top-risk-title").textContent = cfg.topTitle;
    $("btn-sort-count").textContent = cfg.sortCount;
    document.querySelectorAll("[data-mode]").forEach(function (b) {
      b.setAttribute("aria-selected", String(b.dataset.mode === state.mode));
    });
  }

  // ---------- 摘要卡與模型資訊 ----------
  function renderSummary() {
    var n = { high: 0, mid: 0, low: 0 };
    state.stations.forEach(function (s) { n[curRisk(s)] += 1; });
    var total = state.stations.length || 1;
    ["high", "mid", "low"].forEach(function (k) {
      $("n-" + k).textContent = n[k];
      var ratio = Math.round((n[k] / total) * 100);
      $("pct-" + k).textContent = ratio + "%";
      $("bar-" + k).style.width = ratio + "%";
    });
    document.querySelectorAll("[data-risk]").forEach(function (b) {
      b.setAttribute("aria-pressed", String(state.riskFilter === b.dataset.risk));
    });

    if (!state.data) return;
    var m = state.data.model;
    $("m-prec").textContent = pct(m.alert_precision);
    $("m-recall").textContent = pct(m.valid_recall_p70);
    $("m-valid").textContent = m.valid_days ? m.valid_days[0] + " ~ " + m.valid_days[1] : "最近幾天";
    $("m-version").textContent = m.version;

    var dm = state.data.dock_model;
    if (dm) {
      $("dm-prec").textContent = pct(dm.alert_precision);
      $("dm-recall").textContent = pct(dm.valid_recall_p70);
      $("dm-auc").textContent = dm.valid_pr_auc != null ? dm.valid_pr_auc.toFixed(3) : "—";
      $("dm-valid").textContent = dm.valid_days ? dm.valid_days[0] + " ~ " + dm.valid_days[1] : "最近幾天";
    }
  }

  // ---------- 互動窗格 ①：兩區即時對比 + Top 5 風險快顯 ----------
  function renderInsights() {
    var areas = [
      { key: "大安區", label: "大安區" },
      { key: "臺大公館校區", label: "臺大校區" },
    ];
    var bars = $("area-bars");
    bars.replaceChildren();
    areas.forEach(function (a) {
      var list = state.stations.filter(function (s) { return s.district === a.key; });
      var highN = list.filter(function (s) { return curRisk(s) === "high"; }).length;
      var highRate = list.length ? highN / list.length : 0;
      var bikesSum = 0, docksTotal = 0;
      list.forEach(function (s) { bikesSum += s.bikes; docksTotal += s.total; });
      var fillRate = docksTotal ? bikesSum / docksTotal : 0;

      var row = document.createElement("div");
      row.className = "area-row";
      var nm = document.createElement("span");
      nm.className = "area-name"; nm.textContent = a.label;
      var tr = document.createElement("div");
      tr.className = "area-track";
      var fill = document.createElement("i");
      fill.style.width = Math.max(2, Math.round(highRate * 100)) + "%";
      tr.appendChild(fill);
      var st = document.createElement("span");
      st.className = "area-stat";
      st.textContent = "高風險 " + Math.round(highRate * 100) + "% (" + highN + "/" + list.length + ") · 有車 " + Math.round(fillRate * 100) + "%";
      row.append(nm, tr, st);
      bars.appendChild(row);
    });

    var top = state.stations.slice().sort(function (a, b) { return (curProb(b) || 0) - (curProb(a) || 0); }).slice(0, 5);
    var chips = $("top-chips");
    chips.replaceChildren();
    top.forEach(function (s) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      var nm = document.createElement("span");
      nm.textContent = s.name;
      var pr = document.createElement("span");
      pr.className = "chip-prob risk-" + curRisk(s);
      pr.textContent = pct(curProb(s));
      btn.append(nm, pr);
      btn.addEventListener("click", function () { setActive(s.id, true); });
      chips.appendChild(btn);
    });
  }

  // ---------- 地圖 ----------
  function initMap() {
    if (map || typeof L === "undefined") return;
    map = L.map("map", { zoomControl: true, scrollWheelZoom: true }).setView([25.026, 121.54], 14);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    }).addTo(map);
  }

  function popupNode(s) {
    var cfg = MODE_CFG[state.mode];
    var rk = curRisk(s);
    var pr = curProb(s);
    var div = document.createElement("div");
    var name = document.createElement("div");
    name.className = "pop-name"; name.textContent = s.name;
    var r1 = document.createElement("div");
    r1.className = "pop-row";
    r1.textContent = "現在 " + s.bikes + " 台車 · " + s.docks + " 空位";
    var r2 = document.createElement("div");
    r2.className = "pop-row";
    r2.textContent = "30 分鐘後" + cfg.short + "機率 " + pct(pr);
    var r3 = document.createElement("b");
    r3.style.color = cssVar("--" + rk);
    r3.textContent = cfg.labels[rk];
    div.append(name, r1, r2, r3);
    return div;
  }

  function renderMap() {
    initMap();
    if (!map) return;
    var color = { high: cssVar("--high"), mid: cssVar("--mid"), low: cssVar("--low") };
    var seen = {};
    state.stations.forEach(function (s) {
      seen[s.id] = true;
      var rk = curRisk(s);
      var dimmed = state.riskFilter && rk !== state.riskFilter;
      var isAct = s.id === state.active;
      var style = {
        radius: isAct ? 10 : (rk === "high" ? 8 : 6.5),
        color: isAct ? cssVar("--ink") : "#fff",
        weight: isAct ? 2.5 : 1.5,
        fillColor: color[rk],
        fillOpacity: dimmed ? 0.16 : 0.92,
        opacity: dimmed ? 0.25 : 1,
      };
      var mk = markers[s.id];
      if (!mk) {
        mk = L.circleMarker([s.lat, s.lon], style).addTo(map);
        mk.on("click", function () { setActive(s.id, false); });
        markers[s.id] = mk;
      } else {
        mk.setStyle(style);
      }
      mk.bindPopup(popupNode(s));
      if (!dimmed && (rk === "high" || isAct)) mk.bringToFront();
    });
    Object.keys(markers).forEach(function (id) {
      if (!seen[id]) { map.removeLayer(markers[id]); delete markers[id]; }
    });
    if (!fitted && state.stations.length) {
      map.fitBounds(state.stations.map(function (s) { return [s.lat, s.lon]; }), { padding: [20, 20] });
      fitted = true;
    }
  }

  // ---------- 互動窗格 ②：站點詳情與附近 400m 推薦替代站 ----------
  function renderInspector() {
    var panel = $("inspector");
    if (!state.active) { panel.hidden = true; return; }
    var s = state.stations.find(function (x) { return x.id === state.active; });
    if (!s) { panel.hidden = true; return; }

    panel.hidden = false;
    $("insp-dist").textContent = s.district === "臺大公館校區" ? "臺大校區" : s.district;
    $("insp-name").textContent = s.name;

    // 30 分鐘前變化趨勢標籤
    var bef = curBefore(s);
    var cur = curStock(s);
    var trendEl = $("insp-trend");
    if (bef != null && bef !== cur) {
      var diff = cur - bef;
      var unit = state.mode === "return" ? "格空位" : "台車";
      trendEl.hidden = false;
      trendEl.className = "insp-trend " + (diff < 0 ? "down" : "up");
      trendEl.textContent = (diff > 0 ? "↑ 比 30 分前多 " : "↓ 比 30 分前少 ") + Math.abs(diff) + " " + unit;
    } else {
      trendEl.hidden = true;
    }

    // 收藏按鈕與導航連結
    var isFav = state.favs.has(s.id);
    var favBtn = $("insp-fav");
    favBtn.setAttribute("aria-pressed", String(isFav));
    favBtn.textContent = isFav ? "★ 已收藏" : "☆ 收藏";
    $("insp-gmap").href = "https://www.google.com/maps/search/?api=1&query=" + s.lat + "," + s.lon;

    // 車柱雙色條
    $("insp-bikes").textContent = s.bikes;
    $("insp-docks").textContent = s.docks;
    $("insp-total").textContent = s.total;
    $("insp-bikes-bar").style.width = (s.total ? Math.round((s.bikes / s.total) * 100) : 0) + "%";

    // 雙預測並列
    $("insp-borrow-box").classList.toggle("is-current", state.mode === "borrow");
    $("insp-return-box").classList.toggle("is-current", state.mode === "return");
    $("insp-prob-borrow").textContent = pct(s.prob);
    var bb = $("insp-badge-borrow");
    bb.className = "badge risk-" + s.risk;
    bb.textContent = MODE_CFG.borrow.labels[s.risk];

    $("insp-prob-return").textContent = state.hasDock ? pct(s.probFull) : "未啟用";
    var rb = $("insp-badge-return");
    rb.className = "badge risk-" + (state.hasDock ? s.riskFull : "low");
    rb.textContent = state.hasDock ? MODE_CFG.return.labels[s.riskFull] : "—";

    // 附近 400m 推薦替代站（依目前模式找風險最低的前 3 站）
    var cfg = MODE_CFG[state.mode];
    $("insp-alt-title").textContent = cfg.altTitle;
    var nearby = state.stations
      .filter(function (o) { return o.id !== s.id; })
      .map(function (o) { return { st: o, km: distanceKm(s, o) }; })
      .filter(function (x) { return x.km <= ALT_RADIUS_KM; })
      .sort(function (a, b) {
        var pa = curProb(a.st) == null ? 1 : curProb(a.st);
        var pb = curProb(b.st) == null ? 1 : curProb(b.st);
        if (Math.abs(pa - pb) > 0.03) return pa - pb;
        return a.km - b.km;
      })
      .slice(0, 3);

    var ul = $("insp-alt-list");
    ul.replaceChildren();
    if (!nearby.length) {
      var li = document.createElement("li");
      li.className = "alt-meta";
      li.textContent = "400 公尺內沒有其他鄰近站點";
      ul.appendChild(li);
    } else {
      nearby.forEach(function (item) {
        var o = item.st;
        var meters = Math.round(item.km * 1000);
        var walkMin = Math.max(1, Math.round(meters / 75));
        var li = document.createElement("li");
        li.className = "alt-item";
        var main = document.createElement("div");
        main.className = "alt-main";
        var nm = document.createElement("span");
        nm.className = "alt-name"; nm.textContent = o.name;
        var meta = document.createElement("span");
        meta.className = "alt-meta";
        meta.textContent = "步行 " + walkMin + " 分（" + meters + "m）· 現有 " + curStock(o) + " " + cfg.unit;
        main.append(nm, meta);
        var pr = document.createElement("span");
        pr.className = "alt-prob chip-prob risk-" + curRisk(o);
        pr.textContent = cfg.short + " " + pct(curProb(o));
        li.append(main, pr);
        li.addEventListener("click", function () { setActive(o.id, true); });
        ul.appendChild(li);
      });
    }
  }

  // ---------- 清單 ----------
  function visibleStations() {
    var q = state.q.trim();
    var list = state.stations.filter(function (s) {
      var areaOk = state.area === "all"
        || (state.area === "fav" ? state.favs.has(s.id) : s.district === state.area);
      var riskOk = !state.riskFilter || curRisk(s) === state.riskFilter;
      return areaOk && riskOk && (!q || s.name.indexOf(q) !== -1);
    });
    if (state.sort === "name") {
      list.sort(function (a, b) { return a.name.localeCompare(b.name, "zh-Hant"); });
    } else if (state.sort === "count") {
      list.sort(function (a, b) { return curStock(a) - curStock(b) || (curProb(b) || 0) - (curProb(a) || 0); });
    } else if (state.sort === "near" && state.pos) {
      list.forEach(function (s) { s.km = distanceKm(state.pos, s); });
      list.sort(function (a, b) { return a.km - b.km; });
    } else {
      list.sort(function (a, b) { return (curProb(b) || 0) - (curProb(a) || 0); });
    }
    return list;
  }

  function stationItem(s) {
    var cfg = MODE_CFG[state.mode];
    var rk = curRisk(s);
    var pr = curProb(s) || 0;
    var li = document.createElement("li");
    li.className = "st" + (s.id === state.active ? " is-active" : "");
    li.tabIndex = 0;
    li.dataset.id = s.id;

    var name = document.createElement("div");
    name.className = "st-name";
    if (state.favs.has(s.id)) {
      var star = document.createElement("span");
      star.className = "st-star"; star.textContent = "★";
      name.appendChild(star);
    }
    name.appendChild(document.createTextNode(s.name));

    var sub = document.createElement("div");
    sub.className = "st-sub";
    var parts = [
      s.district === "臺大公館校區" ? "臺大校區" : s.district,
      state.mode === "return" ? ("空位 " + s.docks + " 格（" + s.bikes + " 台）") : ("可借 " + s.bikes + " 台（" + s.docks + " 空位）"),
    ];
    var bef = curBefore(s);
    var cur = curStock(s);
    if (bef != null && bef !== cur) {
      parts.push((cur > bef ? "+" : "−") + Math.abs(cur - bef) + "/30分");
    }
    if (state.sort === "near" && s.km != null) {
      parts.push(s.km < 1 ? Math.round(s.km * 1000) + "m" : s.km.toFixed(1) + "km");
    }
    sub.textContent = parts.join(" · ");

    var risk = document.createElement("div");
    risk.className = "st-risk";
    var badge = document.createElement("span");
    badge.className = "badge risk-" + rk; badge.textContent = cfg.labels[rk];
    var bar = document.createElement("span");
    bar.className = "bar";
    var fill = document.createElement("i");
    fill.className = "risk-" + rk; fill.style.width = Math.max(2, Math.round(pr * 100)) + "%";
    bar.appendChild(fill);
    var prob = document.createElement("span");
    prob.className = "prob"; prob.textContent = cfg.short + " " + pct(pr);
    risk.append(badge, bar, prob);

    li.append(name, risk, sub);
    li.addEventListener("click", function () { setActive(s.id, true); });
    li.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setActive(s.id, true); } });
    return li;
  }

  function renderList() {
    var list = visibleStations();
    var ol = $("stations");
    ol.replaceChildren();
    if (!list.length) {
      var empty = document.createElement("li");
      empty.className = "empty";
      empty.textContent = state.area === "fav"
        ? "還沒有收藏任何常用站（點選任一站後按「☆ 收藏」）"
        : (state.stations.length ? "找不到符合條件的站" : "還沒有資料");
      ol.appendChild(empty);
    } else {
      list.forEach(function (s) { ol.appendChild(stationItem(s)); });
    }
    $("list-meta").textContent = "共 " + list.length + " 站" + (state.q ? "（搜尋「" + state.q + "」）" : "");

    var chip = $("clear-risk");
    if (state.riskFilter) {
      chip.hidden = false;
      chip.textContent = "已篩選：" + MODE_CFG[state.mode].labels[state.riskFilter] + " ✕";
    } else {
      chip.hidden = true;
    }
  }

  function setActive(id, fromList) {
    state.active = id;
    document.querySelectorAll(".st").forEach(function (el) { el.classList.toggle("is-active", el.dataset.id === id); });
    renderMap();
    renderInspector();
    var mk = markers[id];
    if (mk && map) {
      if (fromList) map.setView(mk.getLatLng(), Math.max(map.getZoom(), 16));
      mk.openPopup();
    }
    if (!fromList) {
      var escId = (typeof CSS !== "undefined" && CSS.escape) ? CSS.escape(id) : id.replace(/["\\]/g, "\\$&");
      var el = document.querySelector('.st[data-id="' + escId + '"]');
      if (el) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }

  function render() {
    renderModeLabels();
    renderStatus();
    renderSummary();
    renderInsights();
    renderMap();
    renderList();
    renderInspector();
  }

  // ---------- 互動控制項 ----------
  document.querySelectorAll("[data-mode]").forEach(function (b) {
    b.addEventListener("click", function () {
      if (b.disabled || state.mode === b.dataset.mode) return;
      state.mode = b.dataset.mode;
      render();
    });
  });

  document.querySelectorAll("[data-risk]").forEach(function (b) {
    b.addEventListener("click", function () {
      state.riskFilter = state.riskFilter === b.dataset.risk ? null : b.dataset.risk;
      renderSummary();
      renderMap();
      renderList();
    });
  });

  $("clear-risk").addEventListener("click", function () {
    state.riskFilter = null;
    renderSummary();
    renderMap();
    renderList();
  });

  document.querySelectorAll("[data-area]").forEach(function (b) {
    b.addEventListener("click", function () {
      state.area = b.dataset.area;
      document.querySelectorAll("[data-area]").forEach(function (o) { o.setAttribute("aria-pressed", String(o === b)); });
      renderList();
    });
  });

  function setSort(sort) {
    state.sort = sort;
    document.querySelectorAll("[data-sort]").forEach(function (o) { o.setAttribute("aria-pressed", String(o.dataset.sort === sort)); });
    renderList();
  }
  document.querySelectorAll("[data-sort]").forEach(function (b) {
    b.addEventListener("click", function () {
      if (b.dataset.sort !== "near") { setSort(b.dataset.sort); return; }
      if (!navigator.geolocation) { $("list-meta").textContent = "這個瀏覽器不能取得位置"; return; }
      $("list-meta").textContent = "取得位置中…";
      navigator.geolocation.getCurrentPosition(function (p) {
        state.pos = { lat: p.coords.latitude, lon: p.coords.longitude };
        setSort("near");
      }, function () {
        $("list-meta").textContent = "沒有取得位置（可能是沒有允許），改用風險排序";
        setSort("risk");
      }, { enableHighAccuracy: false, timeout: 10000, maximumAge: 300000 });
    });
  });

  $("q").addEventListener("input", function (e) { state.q = e.target.value; renderList(); });

  $("insp-fav").addEventListener("click", function () {
    if (!state.active) return;
    if (state.favs.has(state.active)) state.favs.delete(state.active);
    else state.favs.add(state.active);
    saveFavs();
    renderInspector();
    renderList();
  });

  $("insp-close").addEventListener("click", function () {
    state.active = null;
    if (map) map.closePopup();
    renderMap();
    renderList();
    renderInspector();
  });

  $("theme-toggle").addEventListener("click", function () {
    var next = isDarkNow() ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
    updateThemeIcon();
    renderMap();
  });

  initTheme();
  load();
  setInterval(load, REFRESH_MS);
  setInterval(renderStatus, 30 * 1000);
})();
