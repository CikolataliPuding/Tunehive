// Turning what someone types into the address of a Hub's own panel.
// Pure functions, no page access: tested with `node --test web/portal`.

export const DEFAULT_PORT = "8765";
export const PANEL_PATH = "/panel/";

// "192.168.1.200" -> "http://192.168.1.200:8765/panel/"; null when it can't be a Hub.
export function panelUrl(typed) {
  let text = String(typed ?? "").trim();
  if (!text || /\s/.test(text)) return null;
  const hasScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(text);
  // Hubs on a home network speak plain http; https addresses are kept as typed.
  if (!hasScheme) text = "http://" + text; // NOSONAR: a local Hub is http by design
  let url;
  try {
    url = new URL(text);
  } catch {
    return null;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return null;
  if (!url.hostname || url.username || url.password) return null;
  // Only the Hub itself: a typed path, query or fragment is dropped.
  const explicitPort = /^[a-z]+:\/\/(\[[^\]]+\]|[^/:?#]+):\d+/i.test(text);
  if (url.protocol === "http:" && !explicitPort) url.port = DEFAULT_PORT;
  return url.origin + PANEL_PATH;
}

// The Hub part of a panel address, for showing in a list.
export function hubLabel(panel) {
  try {
    const url = new URL(panel);
    return url.host;
  } catch {
    return String(panel);
  }
}

export function isThisComputer(panel) {
  try {
    const host = new URL(panel).hostname;
    return host === "localhost" || host === "127.0.0.1" || host === "[::1]";
  } catch {
    return false;
  }
}

// Addresses only reachable at home or over a VPN such as Tailscale.
export function isPrivateNetwork(panel) {
  let host;
  try {
    host = new URL(panel).hostname;
  } catch {
    return false;
  }
  if (host.endsWith(".local") || host.endsWith(".ts.net") || host.endsWith(".lan")) return true;
  const parts = host.split(".").map(Number);
  if (parts.length !== 4 || parts.some((p) => !Number.isInteger(p) || p < 0 || p > 255)) {
    return false;
  }
  const [a, b] = parts;
  return (
    a === 10 ||
    (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 168) ||
    (a === 100 && b >= 64 && b <= 127) // Tailscale and other carrier-grade NAT ranges
  );
}

// Most recent first, no duplicates, at most `limit`.
export function remember(list, panel, limit = 5) {
  return [panel, ...list.filter((item) => item !== panel)].slice(0, limit);
}
