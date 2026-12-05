// Tunehive Panel: follow the team's training from a phone, whoever started it and wherever
// it runs. It only reads what the Hub already shows the team (metadata, never data), and
// can cancel your own remote jobs. Server text is shown with textContent, never as HTML.
// A module: strict, deferred, and allowed to await at the top level.

// Every string in both languages: [English, Turkish].
const TEXT = {
  panel: ["Panel", "Panel"],
  run: ["Run", "Eğitim"],
  logout: ["Sign out", "Çıkış"],
  signin_title: ["Sign in", "Giriş"],
  signin: ["Sign in", "Giriş yap"],
  signin_help: ["Follow your team's training from your phone. Use the token your Tunehive admin gave you.", "Takımınızın eğitimlerini telefondan takip edin. Tunehive yöneticinizin verdiği token'ı kullanın."],
  hub_label: ["Hub address", "Hub adresi"],
  token_label: ["Hub token", "Hub token'ı"],
  remember: ["Remember on this device", "Bu cihazda hatırla"],
  bad_token: ["That token didn't work. Check it with your admin.", "Bu token çalışmadı. Yöneticinizle kontrol edin."],
  bad_hub: ["Enter the Hub's address, starting with https://", "Hub'ın adresini https:// ile başlayarak girin"],
  unreachable: ["The Hub can't be reached.", "Hub'a ulaşılamıyor."],
  offline: ["No connection to the Hub. Last update: ", "Hub ile bağlantı yok. Son güncelleme: "],
  live: ["Live", "Canlı"],
  training_now: ["Training now", "Şu an eğitilenler"],
  no_runs: ["Nobody is training right now.", "Şu an kimse eğitim yapmıyor."],
  jobs: ["My remote jobs", "Uzak işlerim"],
  no_jobs: ["No remote jobs yet.", "Henüz uzak iş yok."],
  team: ["Team", "Takım"],
  activity: ["Activity", "Etkinlik"],
  close: ["Close", "Kapat"],
  cancel: ["Cancel training", "Eğitimi iptal et"],
  cancel_confirm: ["Cancel this training? It cannot be resumed.", "Bu eğitim iptal edilsin mi? Kaldığı yerden devam edemez."],
  cancel_sent: ["Cancel requested. The training server stops at the next step.", "İptal istendi. Eğitim sunucusu bir sonraki adımda durur."],
  preparing: ["Preparing", "Hazırlanıyor"],
  step: ["Step", "Adım"],
  loss: ["loss", "loss"],
  left: ["left", "kaldı"],
  on: ["on", "·"],
  online: ["online", "çevrimiçi"],
  offline_member: ["offline", "çevrimdışı"],
  seen: ["last seen", "son görülme"],
  no_loss: ["No loss values yet.", "Henüz loss değeri yok."],
  loss_over_steps: ["Training loss by step", "Adıma göre eğitim loss'u"],
  state_queued: ["Queued", "Sırada"],
  state_running: ["Running", "Çalışıyor"],
  state_finished: ["Finished", "Bitti"],
  state_failed: ["Failed", "Başarısız"],
  state_cancelled: ["Cancelled", "İptal edildi"],
  ev_user_online: ["came online", "çevrimiçi oldu"],
  ev_user_offline: ["went offline", "çevrimdışı oldu"],
  ev_assistant_created: ["created assistant", "asistan oluşturdu:"],
  ev_dataset_loaded: ["loaded a dataset for", "veri seti yükledi:"],
  ev_training_started: ["started training", "eğitim başlattı:"],
  ev_training_progress: ["is training", "eğitiyor:"],
  ev_training_finished: ["finished training", "eğitimi bitirdi:"],
  ev_training_failed: ["training failed:", "eğitimi başarısız oldu:"],
  ev_training_cancelled: ["cancelled training", "eğitimi iptal etti:"],
  ev_evaluation_done: ["evaluated", "değerlendirdi:"],
  ev_version_created: ["created a version of", "versiyon oluşturdu:"],
  ev_version_submitted: ["submitted a version of", "versiyon gönderdi:"],
  ev_version_approved: ["approved a version of", "versiyon onayladı:"],
  ev_version_rejected: ["rejected a version of", "versiyon reddetti:"],
  ev_version_published: ["published a version of", "versiyon yayınladı:"],
  ev_version_rolled_back: ["rolled back", "geri aldı:"],
  ev_knowledge_indexed: ["indexed documents for", "belgeleri indeksledi:"],
  ev_questions_generated: ["generated questions for", "soru üretti:"],
  ev_feedback_received: ["rated an answer of", "bir cevabı puanladı:"],
  someone: ["Someone", "Biri"],
  connected: ["Connected to", "Bağlı Hub:"],
  on_server: ["on", "çalıştığı yer:"],
  own_pc: ["on their own computer", "kendi bilgisayarında"],
};
const LANG = (navigator.language || "en").toLowerCase().startsWith("tr") ? "tr" : "en";
const T = Object.fromEntries(
  Object.entries(TEXT).map(([key, [english, turkish]]) => [key, LANG === "tr" ? turkish : english]),
);
const HUB_KEY = "tunehive.panel.hub";
const TOKEN_KEY = "tunehive.panel.token";
const POLL_MS = 5000;
const API = "/api/v1";
// Served by the Hub itself (under /panel/): talk to this origin, no address to enter.
const ON_HUB = location.pathname.startsWith("/panel");

const $ = (id) => document.getElementById(id);
const state = {
  hub: "", token: null, me: null, names: new Map(), jobs: [], runs: [],
  selected: null, points: [], pointsAfter: 0, timer: null, lastOk: null,
};

const numberFormat = new Intl.NumberFormat(LANG, { maximumFractionDigits: 3 });
const timeFormat = new Intl.DateTimeFormat(LANG, { hour: "2-digit", minute: "2-digit" });
const relative = new Intl.RelativeTimeFormat(LANG, { numeric: "auto" });

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function duration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  const unit = (value, name) =>
    new Intl.NumberFormat(LANG, { style: "unit", unit: name, unitDisplay: "narrow" }).format(value);
  if (h > 0) return unit(h, "hour") + " " + unit(m, "minute");
  if (m > 0) return unit(m, "minute");
  return unit(s, "second");
}

function ago(iso) {
  const seconds = (Date.parse(iso) - Date.now()) / 1000;
  const abs = Math.abs(seconds);
  if (abs < 60) return relative.format(Math.round(seconds), "second");
  if (abs < 3600) return relative.format(Math.round(seconds / 60), "minute");
  if (abs < 86400) return relative.format(Math.round(seconds / 3600), "hour");
  return relative.format(Math.round(seconds / 86400), "day");
}

// --- storage: the token stays in this tab unless the user asks to be remembered ---------

function stored(key) {
  try { return localStorage.getItem(key) || sessionStorage.getItem(key); } catch { return null; }
}
function store(key, value, remember) {
  try {
    localStorage.removeItem(key);
    sessionStorage.removeItem(key);
    if (value) (remember ? localStorage : sessionStorage).setItem(key, value);
  } catch { /* private mode: it lives only in memory */ }
}

function hubOrigin(text) {
  // Only an origin: https anywhere, plain http only for this computer.
  let url;
  try { url = new URL(text.trim()); } catch { return null; }
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  if (url.protocol !== "https:" && !(url.protocol === "http:" && local)) return null;
  return url.origin;
}

async function call(method, path) {
  let response;
  try {
    response = await fetch(state.hub + path, {
      method,
      headers: { "Authorization": "Bearer " + state.token },
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    });
  } catch {
    const error = new Error(T.unreachable);
    error.offline = true;
    throw error;
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.message || response.statusText);
    error.status = response.status;
    throw error;
  }
  return data;
}

// --- sign in ------------------------------------------------------------------------------

function translatePage() {
  document.documentElement.lang = LANG;
  const labelled = [...document.querySelectorAll("[data-t]")].filter((node) => T[node.dataset.t]);
  labelled.forEach((node) => { node.textContent = T[node.dataset.t]; });
  $("live").textContent = T.live;
  $("chart").setAttribute("aria-label", T.loss_over_steps);
}

function showLogin(message) {
  stopPolling();
  $("login").hidden = false;
  $("board").hidden = true;
  $("logout").hidden = true;
  $("live").hidden = true;
  const hub = $("hub");
  hub.closest("form").querySelector("label[for=hub]").hidden = ON_HUB;
  hub.hidden = ON_HUB;
  hub.required = !ON_HUB;
  if (!ON_HUB) hub.value = stored(HUB_KEY) || "";
  const error = $("login-error");
  error.hidden = !message;
  error.textContent = message || "";
  (ON_HUB || hub.value ? $("token") : hub).focus();
}

async function start() {
  state.hub = ON_HUB ? "" : hubOrigin(stored(HUB_KEY) || "") || "";
  state.token = stored(TOKEN_KEY);
  if (!state.token || (!ON_HUB && !state.hub)) return showLogin();
  try {
    state.me = await call("GET", API + "/me");
  } catch (error) {
    if (error.status === 401) { store(TOKEN_KEY, null); return showLogin(T.bad_token); }
    return showLogin(error.message);
  }
  $("login").hidden = true;
  $("board").hidden = false;
  $("hub-name").textContent = T.connected + " " + (ON_HUB ? location.host : new URL(state.hub).host)
    + " · " + state.me.display_name;
  $("logout").hidden = false;
  startPolling();
}

$("login-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const remember = $("remember").checked;
  if (!ON_HUB) {
    const origin = hubOrigin($("hub").value);
    if (!origin) return showLogin(T.bad_hub);
    store(HUB_KEY, origin, true);
  }
  store(TOKEN_KEY, $("token").value.trim(), remember);
  $("token").value = "";
  void start();
});

$("logout").addEventListener("click", () => {
  store(TOKEN_KEY, null);
  state.token = null;
  closeDetail();
  showLogin();
});

// --- polling ------------------------------------------------------------------------------

function startPolling() {
  stopPolling();
  void refresh();
  state.timer = setInterval(() => { if (document.visibilityState === "visible") void refresh(); }, POLL_MS);
}
function stopPolling() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && state.timer) void refresh();
});

async function refresh() {
  try {
    const [team, jobs, latest] = await Promise.all([
      call("GET", API + "/team"),
      call("GET", API + "/jobs"),
      call("GET", API + "/events/latest?limit=30"),
    ]);
    state.lastOk = new Date();
    for (const member of team.members) state.names.set(member.user_id, member.display_name);
    state.jobs = jobs.jobs;
    renderRuns(team.members);
    renderJobs();
    renderTeam(team.members);
    renderActivity(latest.events);
    if (state.selected) await refreshDetail();
    $("offline").hidden = true;
    $("live").hidden = false;
  } catch (error) {
    if (error.status === 401) { store(TOKEN_KEY, null); return showLogin(T.bad_token); }
    $("live").hidden = true;
    const banner = $("offline");
    banner.hidden = false;
    banner.textContent = state.lastOk ? T.offline + timeFormat.format(state.lastOk) : error.message;
  }
}

// --- rendering ----------------------------------------------------------------------------

function progressBar(step, total) {
  const bar = el("div", "bar");
  const fill = el("div", "fill");
  fill.style.width = total ? Math.min(100, (100 * step) / total).toFixed(1) + "%" : "0%";
  bar.append(fill);
  return bar;
}

function runCard(member) {
  const run = member.current_run;
  const card = el("button", "card run");
  card.type = "button";
  const title = el("div", "row");
  title.append(el("strong", "", run.assistant_name || run.assistant_id));
  title.append(el("span", "spacer"));
  title.append(el("span", "muted small", member.display_name));
  card.append(title);
  const where = run.worker_name ? T.on_server + " " + run.worker_name : T.own_pc;
  card.append(el("div", "muted small", [run.base_model_id, where].filter(Boolean).join(" · ")));
  if (run.state === "preparing" || run.step === null) {
    card.append(el("div", "small", T.preparing + "…"));
  } else {
    card.append(progressBar(run.step, run.total_steps));
    const parts = [T.step + " " + numberFormat.format(run.step) + " / " + numberFormat.format(run.total_steps)];
    if (run.loss !== null) parts.push(T.loss + " " + numberFormat.format(run.loss));
    if (run.eta_seconds !== null) parts.push(duration(run.eta_seconds) + " " + T.left);
    card.append(el("div", "small", parts.join(" · ")));
  }
  card.addEventListener("click", () => openDetail(run));
  return card;
}

function renderRuns(members) {
  const training = members.filter((m) => m.current_run);
  state.runs = training.map((m) => m.current_run);
  $("runs").replaceChildren(...training.map(runCard));
  $("no-runs").hidden = training.length > 0;
}

function renderJobs() {
  const recent = state.jobs.slice(0, 10);
  $("jobs").replaceChildren(...recent.map((job) => {
    const card = el("div", "card job");
    const row = el("div", "row");
    row.append(el("strong", "", job.assistant_id));
    row.append(el("span", "spacer"));
    row.append(el("span", "badge " + job.state, T["state_" + job.state] || job.state));
    card.append(row);
    const where = [job.worker_name, ago(job.started_at || job.created_at)].filter(Boolean);
    card.append(el("div", "muted small", where.join(" · ")));
    if (job.progress && job.state === "running") card.append(progressBar(job.progress.step, job.progress.total_steps));
    return card;
  }));
  $("no-jobs").hidden = recent.length > 0;
}

function memberStatus(member) {
  if (member.online) return T.online;
  if (member.last_seen) return T.seen + " " + ago(member.last_seen);
  return T.offline_member;
}

function renderTeam(members) {
  $("team").replaceChildren(...members.map((member) => {
    const item = el("li", "member");
    item.append(el("span", "dot " + (member.online ? "on" : "off")));
    item.append(el("span", "", member.display_name));
    item.append(el("span", "spacer"));
    item.append(el("span", "muted small", memberStatus(member)));
    return item;
  }));
}

function eventText(event) {
  const key = "ev_" + event.type.replaceAll(".", "_");
  const who = state.names.get(event.actor) || T.someone;
  const what = event.assistant_id || "";
  let text = who + " " + (T[key] || event.type) + (what ? " " + what : "");
  if (event.version_id) text += " (" + event.version_id + ")";
  return text;
}

function renderActivity(events) {
  const shown = events.filter((r) => r.event.type !== "training.progress").reverse();
  $("activity").replaceChildren(...shown.map((received) => {
    const item = el("li", "event");
    item.append(el("span", "", eventText(received.event)));
    item.append(el("span", "spacer"));
    item.append(el("span", "muted small", ago(received.received_at)));
    return item;
  }));
}

// --- one run: loss chart and cancel -------------------------------------------------------

function openDetail(run) {
  state.selected = run;
  state.points = [];
  state.pointsAfter = 0;
  $("detail-title").textContent = (run.assistant_name || run.assistant_id) + " · " + run.run_id;
  $("detail").hidden = false;
  $("chart").replaceChildren();
  $("chart-note").textContent = "";
  refreshDetail().catch((error) => { $("chart-note").textContent = error.message; });
  $("detail").scrollIntoView({ behavior: "smooth", block: "start" });
}

function closeDetail() {
  state.selected = null;
  $("detail").hidden = true;
}
$("detail-close").addEventListener("click", closeDetail);

function jobFor(runId) {
  return state.jobs.find((job) => job.run_id === runId && (job.state === "queued" || job.state === "running"));
}

async function refreshDetail() {
  const run = state.selected;
  if (!run) return;
  for (;;) {
    const page = await call("GET", API + "/runs/" + encodeURIComponent(run.run_id) + "/events?after=" + state.pointsAfter);
    for (const received of page.events) {
      state.pointsAfter = received.seq;
      const event = received.event;
      if (event.type === "training.progress" && event.payload.loss !== null) {
        state.points.push([event.payload.step, event.payload.loss]);
      }
    }
    if (page.next_after === null) break;
  }
  drawChart();
  const job = jobFor(run.run_id);
  const cancel = $("cancel");
  cancel.hidden = !job || job.cancel_requested;
}

function drawChart() {
  const svg = $("chart");
  const ns = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  const points = state.points;
  if (points.length < 2) {
    $("chart-note").textContent = points.length ? T.loss + " " + numberFormat.format(points[0][1]) : T.no_loss;
    return;
  }
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs) || 1;
  const y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = 8, w = 320, h = 140;
  const sx = (x) => pad + ((x - x0) / (x1 - x0 || 1)) * (w - 2 * pad);
  const sy = (y) => h - pad - ((y - y0) / (y1 - y0 || 1)) * (h - 2 * pad);
  const line = document.createElementNS(ns, "polyline");
  line.setAttribute("points", points.map((p) => sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" "));
  line.setAttribute("class", "loss-line");
  svg.append(line);
  const last = points.at(-1);
  $("chart-note").textContent = T.loss_over_steps + ": " + numberFormat.format(ys[0]) + " → "
    + numberFormat.format(last[1]) + " (" + T.step + " " + numberFormat.format(last[0]) + ")";
}

$("cancel").addEventListener("click", async () => {
  const job = state.selected && jobFor(state.selected.run_id);
  if (!job || !window.confirm(T.cancel_confirm)) return;
  try {
    await call("POST", API + "/jobs/" + encodeURIComponent(job.job_id) + "/cancel");
    $("cancel").hidden = true;
    $("chart-note").textContent = T.cancel_sent;
  } catch (error) {
    $("chart-note").textContent = error.message;
  }
});

// --- start --------------------------------------------------------------------------------

async function registerWorker() {
  if (!("serviceWorker" in navigator) || !window.isSecureContext) return;
  try {
    await navigator.serviceWorker.register("sw.js");
  } catch {
    // The panel works without it, just not offline.
  }
}

translatePage();
await registerWorker();
await start();
