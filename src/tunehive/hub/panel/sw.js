// Tunehive Panel service worker: keeps the app's own files for opening without a connection.
// It never stores Hub responses: training data and tokens are not cached.
"use strict";

const CACHE = "tunehive-panel-v1";
const SHELL = ["./", "app.js", "app.css", "logo.svg", "manifest.webmanifest", "icon-192.png", "icon-512.png"];

async function install() {
  const cache = await caches.open(CACHE);
  await cache.addAll(SHELL);
  await self.skipWaiting();
}

async function activate() {
  const keys = await caches.keys();
  await Promise.all(keys.filter((key) => key !== CACHE).map((key) => caches.delete(key)));
  await self.clients.claim();
}

// Network first, so an updated Hub is used at once; the cached copy only when offline.
async function networkFirst(request) {
  try {
    const response = await fetch(request);
    if (response.ok) {
      const cache = await caches.open(CACHE);
      await cache.put(request, response.clone());
    }
    return response;
  } catch {
    return (await caches.match(request)) || Response.error();
  }
}

self.addEventListener("install", (event) => event.waitUntil(install()));
self.addEventListener("activate", (event) => event.waitUntil(activate()));
self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  // Only this app's own files; everything else (the Hub API) goes straight to the network.
  if (request.method !== "GET" || url.origin !== self.location.origin || url.pathname.includes("/api/")) return;
  event.respondWith(networkFirst(request));
});
