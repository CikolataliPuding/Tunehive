// Tunehive's start page: remembers Hub addresses on this device and opens a Hub's own
// panel. It sends nothing anywhere: it only navigates to the address the user chose.

import { hubLabel, isPrivateNetwork, isThisComputer, panelUrl, remember } from "./address.js";

const HUBS_KEY = "tunehive.portal.hubs";
const LANG_KEY = "tunehive.portal.lang";
const LOCAL = "localhost";

// [English, Turkish]; data-t attributes name the entries.
const TEXT = {
  title: ["Follow your training from anywhere on your network", "Eğitimlerinizi ağınızın her yerinden takip edin"],
  lead: ["Tunehive runs on your own computers. Enter the address of your Hub (your team's server) or use this computer, and its panel opens. This site only takes you there: it never sees your data or your token.", "Tunehive kendi bilgisayarlarınızda çalışır. Hub'ınızın (takım sunucunuzun) adresini girin ya da bu bilgisayarı seçin; paneli açılır. Bu site sizi yalnızca oraya götürür: verilerinizi ve token'ınızı hiç görmez."],
  recent: ["Your Hubs", "Hub'larınız"],
  connect: ["Open a Hub", "Bir Hub açın"],
  team: ["Team Hub", "Takım Hub'ı"],
  team_hint: ["A server on your network", "Ağınızdaki bir sunucu"],
  local: ["This computer", "Bu bilgisayar"],
  local_hint: ["A Hub running here", "Burada çalışan bir Hub"],
  address: ["Hub address", "Hub adresi"],
  address_hint: ["Without a port, Tunehive's 8765 is used. Your admin knows the address.", "Port yazmazsanız Tunehive'ın 8765 portu kullanılır. Adresi yöneticiniz bilir."],
  open: ["Open the panel", "Paneli aç"],
  private_note: ["This address works at home or at work on the same network, or anywhere over a VPN such as Tailscale.", "Bu adres evde ya da işte aynı ağdayken, veya her yerden Tailscale gibi bir VPN ile çalışır."],
  trouble: ["It doesn't open?", "Açılmıyor mu?"],
  t_network: ["Your phone or computer must be on the same network as the Hub (the same Wi-Fi), or connected to it with a VPN such as Tailscale.", "Telefonunuz ya da bilgisayarınız Hub ile aynı ağda (aynı Wi-Fi'de) olmalı ya da ona Tailscale gibi bir VPN ile bağlı olmalı."],
  t_listen: ["The Hub must listen on the network: <code>tunehive-hub serve --host 0.0.0.0</code>. By default it only answers on its own computer.", "Hub ağı dinlemeli: <code>tunehive-hub serve --host 0.0.0.0</code>. Varsayılan olarak yalnızca kendi bilgisayarında yanıt verir."],
  t_token: ["The panel asks for a token: your Tunehive admin creates one for you with <code>tunehive-hub user add \"Your name\"</code>.", "Panel bir token ister: Tunehive yöneticiniz onu <code>tunehive-hub user add \"Adınız\"</code> ile sizin için oluşturur."],
  t_http: ["The browser may warn that the page is not secure (plain http on your own network). Your token still only goes to your Hub.", "Tarayıcı sayfanın güvenli olmadığını söyleyebilir (kendi ağınızda düz http). Token'ınız yine yalnızca Hub'ınıza gider."],
  start: ["Start a Hub", "Hub kurun"],
  s_install: ["Install Tunehive on the computer that stays on (with uv): <code>uv tool install git+https://github.com/CikolataliPuding/Tunehive</code>, or set it up from Studio over SSH.", "Tunehive'ı açık kalan bilgisayara kurun (uv ile): <code>uv tool install git+https://github.com/CikolataliPuding/Tunehive</code>, ya da Studio'dan SSH ile kurun."],
  s_serve: ["Start the Hub: <code>tunehive-hub serve --host 0.0.0.0</code>", "Hub'ı başlatın: <code>tunehive-hub serve --host 0.0.0.0</code>"],
  s_user: ["Add yourself: <code>tunehive-hub user add \"Your name\" --role admin</code> (keep the token it prints private).", "Kendinizi ekleyin: <code>tunehive-hub user add \"Adınız\" --role admin</code> (yazdığı token'ı kimseyle paylaşmayın)."],
  s_studio: ["In Studio: Team server → the Hub's address and your token.", "Studio'da: Takım sunucusu → Hub'ın adresi ve token'ınız."],
  footer: ["Tunehive: private AI assistants on your own hardware.", "Tunehive: kendi donanımınızda özel yapay zekâ asistanları."],
  lang_other: ["Türkçe", "English"],
  bad_address: ["That is not a Hub address. Example: 192.168.1.200 or lab.local:8765", "Bu bir Hub adresi değil. Örnek: 192.168.1.200 ya da lab.local:8765"],
  remove: ["Remove", "Kaldır"],
  this_computer: ["This computer", "Bu bilgisayar"],
};
// Entries whose text holds <code> markup; every other entry is set as plain text.
const MARKUP = new Set(["t_listen", "t_token", "s_install", "s_serve", "s_user"]);

const $ = (id) => document.getElementById(id);
let lang = 0;
let mode = "team";

function read(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}

function write(key, value) {
  try { localStorage.setItem(key, value); } catch { /* private mode: nothing kept */ }
}

function hubs() {
  try {
    const list = JSON.parse(read(HUBS_KEY) || "[]");
    return Array.isArray(list) ? list.filter((item) => panelUrl(item) === item) : [];
  } catch {
    return [];
  }
}

function t(key) {
  return TEXT[key][lang];
}

function applyLanguage() {
  document.documentElement.lang = lang ? "tr" : "en";
  for (const node of document.querySelectorAll("[data-t]")) {
    const key = node.dataset.t;
    if (!TEXT[key]) continue;
    if (MARKUP.has(key)) node.innerHTML = t(key); // our own fixed strings, never user input
    else node.textContent = t(key);
  }
  $("lang").textContent = t("lang_other");
  showRecent();
}

function showRecent() {
  const list = hubs();
  const recent = $("recent");
  recent.replaceChildren();
  for (const panel of list) {
    const item = document.createElement("li");
    const open = document.createElement("button");
    open.type = "button";
    open.className = "open";
    const name = document.createElement("strong");
    name.textContent = isThisComputer(panel) ? t("this_computer") : hubLabel(panel);
    const where = document.createElement("span");
    where.className = "muted small";
    where.textContent = panel;
    open.append(name, where);
    open.addEventListener("click", () => go(panel));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove small";
    remove.textContent = t("remove");
    remove.addEventListener("click", () => {
      write(HUBS_KEY, JSON.stringify(hubs().filter((item) => item !== panel)));
      showRecent();
    });
    item.append(open, remove);
    recent.append(item);
  }
  $("recent-section").hidden = list.length === 0;
}

function choose(next) {
  mode = next;
  for (const [id, value] of [["choose-team", "team"], ["choose-local", "local"]]) {
    $(id).classList.toggle("selected", mode === value);
    $(id).setAttribute("aria-selected", String(mode === value));
  }
  const address = $("address");
  address.value = mode === "local" ? LOCAL : "";
  address.readOnly = mode === "local";
  $("error").hidden = true;
  updateNote();
  if (mode === "team") address.focus();
}

function updateNote() {
  const panel = panelUrl($("address").value);
  $("private-note").hidden = !(panel && isPrivateNetwork(panel));
}

function go(panel) {
  write(HUBS_KEY, JSON.stringify(remember(hubs(), panel)));
  window.location.assign(panel);
}

function start() {
  const saved = read(LANG_KEY);
  lang = saved === "tr" || (saved === null && /^tr\b/i.test(navigator.language || "")) ? 1 : 0;
  applyLanguage();
  $("lang").addEventListener("click", () => {
    lang = 1 - lang;
    write(LANG_KEY, lang ? "tr" : "en");
    applyLanguage();
  });
  $("choose-team").addEventListener("click", () => choose("team"));
  $("choose-local").addEventListener("click", () => choose("local"));
  $("address").addEventListener("input", () => {
    $("error").hidden = true;
    updateNote();
  });
  $("open-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const panel = panelUrl($("address").value);
    if (!panel) {
      $("error").textContent = t("bad_address");
      $("error").hidden = false;
      return;
    }
    go(panel);
  });
}

start();
