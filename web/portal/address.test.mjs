import { test } from "node:test";
import assert from "node:assert/strict";

import { hubLabel, isPrivateNetwork, isThisComputer, panelUrl, remember } from "./address.js";

test("a bare address gets http and the Hub's port", () => {
  assert.equal(panelUrl("192.168.1.200"), "http://192.168.1.200:8765/panel/");
  assert.equal(panelUrl(" lab.local "), "http://lab.local:8765/panel/");
  assert.equal(panelUrl("localhost"), "http://localhost:8765/panel/");
});

test("a typed port, scheme or https address is kept", () => {
  assert.equal(panelUrl("192.168.1.200:9000"), "http://192.168.1.200:9000/panel/");
  assert.equal(panelUrl("http://lab:8765/panel/"), "http://lab:8765/panel/");
  assert.equal(panelUrl("https://hub.example.ts.net"), "https://hub.example.ts.net/panel/");
  assert.equal(panelUrl("[::1]:8765"), "http://[::1]:8765/panel/");
});

test("paths, queries and fragments are dropped", () => {
  assert.equal(panelUrl("lab:8765/admin?x=1#y"), "http://lab:8765/panel/");
});

test("anything that can't be a Hub is refused", () => {
  for (const bad of ["", "   ", "javascript:alert(1)", "ftp://lab", "a b", "http://user:pw@lab",
    "data:text/html,hi", "http://"]) {
    assert.equal(panelUrl(bad), null, bad);
  }
});

test("labels and kinds of address", () => {
  assert.equal(hubLabel("http://192.168.1.200:8765/panel/"), "192.168.1.200:8765");
  assert.ok(isThisComputer("http://localhost:8765/panel/"));
  assert.ok(!isThisComputer("http://192.168.1.200:8765/panel/"));
  assert.ok(isPrivateNetwork("http://192.168.1.200:8765/panel/"));
  assert.ok(isPrivateNetwork("http://100.99.111.15:8765/panel/"));
  assert.ok(isPrivateNetwork("https://lab.tail1234.ts.net/panel/"));
  assert.ok(!isPrivateNetwork("https://hub.example.com/panel/"));
});

test("recent Hubs: newest first, no duplicates, five at most", () => {
  let list = [];
  for (const n of [1, 2, 3, 4, 5, 6]) list = remember(list, `h${n}`);
  assert.deepEqual(list, ["h6", "h5", "h4", "h3", "h2"]);
  assert.deepEqual(remember(list, "h3"), ["h3", "h6", "h5", "h4", "h2"]);
});
