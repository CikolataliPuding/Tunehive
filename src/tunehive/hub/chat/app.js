// Tunehive Chat: talk to your team's published assistants and rate the answers.
// Everything the server or the user writes is shown with textContent, never as HTML.
"use strict";

const TEXT = {
  en: {
    chat: "Chat", logout: "Sign out", token_label: "Hub token", signin_title: "Sign in", signin: "Sign in",
    signin_help: "Paste the token your Tunehive admin gave you. It stays in this browser tab only.",
    nothing_title: "No assistant is published yet",
    nothing_help: "When a reviewer publishes a version in Tunehive Studio, it appears here.",
    send: "Send", placeholder: "Ask a question…", thinking: "Thinking…",
    privacy: "Answers come from your team's own server. Ratings help the team improve the assistant.",
    bad_token: "That token didn't work. Check it with your admin.",
    unreachable: "The team server can't be reached.",
    error: "Something went wrong: ", helpful: "Helpful", not_helpful: "Not helpful",
    comment: "What was wrong or missing? (optional)", thanks: "Thanks for the feedback.",
    you: "You", version: "version", cut: "(the answer was cut off)",
  },
  tr: {
    chat: "Sohbet", logout: "Çıkış", token_label: "Hub token'ı", signin_title: "Giriş", signin: "Giriş yap",
    signin_help: "Tunehive yöneticinizin verdiği token'ı yapıştırın. Yalnızca bu tarayıcı sekmesinde kalır.",
    nothing_title: "Henüz yayında bir asistan yok",
    nothing_help: "Bir gözden geçiren Tunehive Studio'da bir versiyon yayınladığında burada görünür.",
    send: "Gönder", placeholder: "Bir soru sorun…", thinking: "Düşünüyor…",
    privacy: "Cevaplar takımınızın kendi sunucusundan gelir. Puanlar takımın asistanı geliştirmesine yardım eder.",
    bad_token: "Bu token çalışmadı. Yöneticinizle kontrol edin.",
    unreachable: "Takım sunucusuna ulaşılamıyor.",
    error: "Bir sorun oluştu: ", helpful: "Faydalı", not_helpful: "Faydalı değil",
    comment: "Ne yanlış ya da eksikti? (isteğe bağlı)", thanks: "Geri bildiriminiz için teşekkürler.",
    you: "Siz", version: "versiyon", cut: "(cevap kesildi)",
  },
};
const LANG = (navigator.language || "en").toLowerCase().startsWith("tr") ? "tr" : "en";
const T = TEXT[LANG];
const TOKEN_KEY = "tunehive.chat.token";

const $ = (id) => document.getElementById(id);
const state = { token: null, history: [], busy: false };

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function readToken() {
  try { return sessionStorage.getItem(TOKEN_KEY); } catch { return null; }
}
function saveToken(token) {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token); else sessionStorage.removeItem(TOKEN_KEY);
  } catch { /* private mode: the token lives only in memory */ }
}

async function call(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: {
        "Authorization": "Bearer " + state.token,
        ...(body ? { "Content-Type": "application/json" } : {}),
      },
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error(T.unreachable);
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.message || response.statusText);
    error.status = response.status;
    throw error;
  }
  return data;
}

function translatePage() {
  document.documentElement.lang = LANG;
  for (const node of document.querySelectorAll("[data-t]")) {
    const key = node.getAttribute("data-t");
    if (T[key]) node.textContent = T[key];
  }
  $("question").placeholder = T.placeholder;
  $("token-label").textContent = T.token_label;
  $("question-label").textContent = T.placeholder;
}

function showLogin(message) {
  $("login").hidden = false;
  $("chat").hidden = true;
  $("assistant").hidden = true;
  $("logout").hidden = true;
  $("who").textContent = "";
  const error = $("login-error");
  error.hidden = !message;
  error.textContent = message || "";
  $("token").focus();
}

async function start() {
  state.token = readToken();
  if (!state.token) return showLogin();
  let me;
  try {
    me = await call("GET", "/api/v1/me");
  } catch (error) {
    if (error.status === 401) { saveToken(null); return showLogin(T.bad_token); }
    return showLogin(error.message);
  }
  $("login").hidden = true;
  $("chat").hidden = false;
  $("logout").hidden = false;
  $("who").textContent = me.display_name;
  const models = await call("GET", "/v1/models");
  const select = $("assistant");
  select.replaceChildren();
  for (const model of models.data) {
    const option = el("option", "", model.name);
    option.value = model.id;
    select.append(option);
  }
  const none = models.data.length === 0;
  $("empty").hidden = !none;
  $("ask").hidden = none;
  select.hidden = none;
  if (!none) $("question").focus();
}

function addBubble(role, text) {
  const bubble = el("div", "bubble " + role);
  bubble.append(el("div", "who", role === "user" ? T.you : $("assistant").selectedOptions[0]?.textContent || ""));
  const body = el("div", "text", text);
  bubble.append(body);
  $("conversation").append(bubble);
  bubble.scrollIntoView({ behavior: "smooth", block: "end" });
  return bubble;
}

function addRating(bubble, completionId) {
  const row = el("div", "rating");
  const up = el("button", "ghost", "👍 " + T.helpful);
  const down = el("button", "ghost", "👎 " + T.not_helpful);
  const comment = el("input", "comment");
  comment.placeholder = T.comment;
  comment.maxLength = 2000;
  comment.hidden = true;
  const done = el("span", "muted small", "");
  async function rate(rating) {
    up.disabled = down.disabled = true;
    try {
      await call("POST", "/api/v1/feedback", {
        completion_id: completionId, rating, comment: comment.value.trim() || null,
      });
      done.textContent = T.thanks;
      comment.hidden = true;
    } catch (error) {
      done.textContent = T.error + error.message;
      up.disabled = down.disabled = false;
    }
  }
  up.addEventListener("click", () => { void rate("up"); });
  down.addEventListener("click", () => {
    if (comment.hidden) { comment.hidden = false; comment.focus(); return; }
    void rate("down");
  });
  comment.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); void rate("down"); }
  });
  row.append(up, down, comment, done);
  bubble.append(row);
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || state.busy) return;
  state.busy = true;
  $("send").disabled = true;
  $("question").value = "";
  state.history.push({ role: "user", content: question });
  addBubble("user", question);
  const pending = addBubble("assistant", T.thinking);
  pending.classList.add("pending");
  try {
    const answer = await call("POST", "/v1/chat/completions", {
      model: $("assistant").value,
      messages: state.history.slice(-20),
      max_tokens: 512,
    });
    const choice = answer.choices[0];
    let text = choice.message.content;
    if (choice.finish_reason === "length") text += " " + T.cut;
    pending.querySelector(".text").textContent = text;
    pending.classList.remove("pending");
    pending.querySelector(".who").textContent += " · " + answer.tunehive.version_id;
    state.history.push({ role: "assistant", content: choice.message.content });
    addRating(pending, answer.id);
  } catch (error) {
    pending.querySelector(".text").textContent = T.error + error.message;
    pending.classList.add("failed");
    state.history.pop();
  } finally {
    state.busy = false;
    $("send").disabled = false;
    $("question").focus();
  }
}

document.addEventListener("DOMContentLoaded", () => {
  translatePage();
  $("login-form").addEventListener("submit", (event) => {
    event.preventDefault();
    saveToken($("token").value.trim());
    $("token").value = "";
    start().catch((error) => showLogin(error.message));
  });
  $("logout").addEventListener("click", () => {
    saveToken(null);
    state.history = [];
    $("conversation").replaceChildren();
    showLogin();
  });
  $("assistant").addEventListener("change", () => {
    state.history = [];
    $("conversation").replaceChildren();
  });
  $("ask").addEventListener("submit", (event) => { void ask(event); });
  $("question").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("ask").requestSubmit(); }
  });
  start().catch((error) => showLogin(error.message));
});
